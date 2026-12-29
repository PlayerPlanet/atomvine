"""Tests of the experimental sink4 pair copula (atomvine.experimental.Sink4Bicop)."""

import json
import subprocess
import sys
import time
import warnings

import numpy as np
import pytest

import atomvine as av
from atomvine import _core

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from atomvine.experimental import ExperimentalWarning, FitControlsSink4, Sink4Bicop

ref = pytest.importorskip("_sink4_reference")  # tests/_sink4_reference.py, needs scipy

pytestmark = pytest.mark.filterwarnings("ignore::atomvine.experimental.ExperimentalWarning")


def gaussian(n, seed, rho=0.6):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    return av.to_pseudo_obs(z)


def three_clusters(n, seed, sd=0.35):
    rng = np.random.default_rng(seed)
    mu = np.array([[-1.5, -1.5], [0.0, 1.5], [1.5, -0.5]])
    return av.to_pseudo_obs(mu[rng.integers(0, 3, n)] + sd * rng.standard_normal((n, 2)))


@pytest.fixture(scope="module")
def gauss_fit():
    u = gaussian(3000, 11)
    return u, Sink4Bicop.from_data(u, FitControlsSink4(auto=False))


@pytest.fixture(scope="module")
def cluster_fit():
    u = three_clusters(3000, 11)
    return u, Sink4Bicop.from_data(u)


def grid_points(k=17):
    x = np.concatenate([[0.0, 1e-9, 0.003], np.linspace(0.02, 0.98, k), [0.997, 1 - 1e-9, 1.0]])
    return np.array([[a, b] for a in x for b in x])


# ---- experimental warning -------------------------------------------------------------------
def test_import_warns_once_per_process():
    code = (
        "import warnings; warnings.simplefilter('always');"
        "import numpy as np; import atomvine.experimental as e;"
        "e.Sink4Bicop(); e.Sink4Bicop.from_data(np.random.default_rng(0).random((50, 2)))"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert r.stderr.count("experimental research preview") == 1
    assert "ExperimentalWarning" in r.stderr
    assert issubclass(ExperimentalWarning, FutureWarning)


# ---- parity with the numpy prototype ---------------------------------------------------------
@pytest.mark.parametrize("lam, q", [(3.0, 4.0), (0.3, 2.0)])
def test_parity_fixed_penalty(lam, q):
    u = three_clusters(2000, 5)
    b = Sink4Bicop.from_data(u, FitControlsSink4(auto=False, lam=lam, q=q))
    f = ref.fit(ref.basis().grid.counts(u), lam=lam, q=q)
    assert b.fit_iterations == f.iterations
    assert b.edf == pytest.approx(f.edf, abs=1e-6)
    assert b._info["loglik"] / b.nobs == pytest.approx(f.mean_loglik, abs=1e-10)
    # basis signs are arbitrary in the prototype (LAPACK); the package makes every basis
    # function positive at the top node
    s = np.sign(ref.basis().E[:, -1])
    np.testing.assert_allclose(b.theta, f.theta * np.outer(s, s), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(b.gamma, f.gamma, rtol=1e-6, atol=1e-8)
    x, c = grid_points(), f.copula
    np.testing.assert_allclose(b.pdf(x), c.pdf(x), rtol=1e-7)
    np.testing.assert_allclose(b.hfunc1(x), c.hfunc1(x), rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(b.hfunc2(x), c.hfunc2(x), rtol=1e-7, atol=1e-12)
    # where the density vanishes (between clusters, q = 0 or 1) h is flat and its inverse is
    # not unique, so check that the package's inverse inverts the prototype's h
    v = b.hinv1(x)
    np.testing.assert_allclose(c.hfunc1(np.column_stack([x[:, 0], v])), x[:, 1], atol=1e-9)
    u = b.hinv2(x)
    np.testing.assert_allclose(c.hfunc2(np.column_stack([u, x[:, 1]])), x[:, 0], atol=1e-9)
    inner = (x > 0.01).all(axis=1) & (x < 0.99).all(axis=1) & (c.pdf(x) > 0.1)
    np.testing.assert_allclose(v[inner], c.hinv1(x)[inner], rtol=1e-7)


def test_parity_fit_auto(cluster_fit):
    u, b = cluster_fit
    f = ref.fit_auto(ref.basis().grid.counts(u))
    assert b.penalty == f.penalty
    assert b.edf == pytest.approx(f.edf, abs=1e-6)
    x = grid_points()
    # KL-type check on held-out data: mean |log c_cpp - log c_ref| (research parity: 0.0000 mnats)
    v = three_clusters(5000, 99)
    assert np.mean(np.abs(b.logpdf(v) - np.log(f.copula.pdf(v)))) < 1e-8
    np.testing.assert_allclose(b.pdf(x), f.copula.pdf(x), rtol=1e-7)


# ---- copula properties -------------------------------------------------------------------------
@pytest.mark.parametrize("which", ["gauss_fit", "cluster_fit"])
def test_margins_uniform(which, request):
    _, b = request.getfixturevalue(which)
    assert b.margin_error < 1e-9
    x = np.linspace(0, 1, 41)
    ones = np.ones_like(x)
    np.testing.assert_allclose(b.cdf(np.column_stack([x, ones])), x, atol=1e-9)
    np.testing.assert_allclose(b.cdf(np.column_stack([ones, x])), x, atol=1e-9)
    np.testing.assert_allclose(b.hfunc1(np.column_stack([x, ones])), 1.0, atol=1e-9)
    np.testing.assert_allclose(b.hfunc2(np.column_stack([ones, x])), 1.0, atol=1e-9)
    np.testing.assert_allclose(b.hfunc1(np.column_stack([x, 0 * x])), 0.0, atol=1e-12)
    # the density integrates to one along each argument (midpoint rule on a fine grid)
    t = (np.arange(20000) + 0.5) / 20000
    for a in (0.01, 0.4, 0.93):
        col = np.column_stack([np.full_like(t, a), t])
        assert b.pdf(col).mean() == pytest.approx(1.0, abs=1e-4)


def test_cdf_is_integral_of_hfunc(cluster_fit):
    _, b = cluster_fit
    t = (np.arange(40000) + 0.5) / 40000
    for u1, u2 in [(0.3, 0.6), (0.9, 0.2), (0.05, 0.95)]:
        x = t * u1  # C(u1, u2) = int_0^u1 h1(x, u2) dx
        quad = u1 * b.hfunc1(np.column_stack([x, np.full_like(x, u2)])).mean()
        assert b.cdf(np.array([[u1, u2]]))[0] == pytest.approx(quad, abs=1e-6)


@pytest.mark.parametrize("which", ["gauss_fit", "cluster_fit"])
def test_h_hinv_round_trip(which, request):
    _, b = request.getfixturevalue(which)
    rng = np.random.default_rng(0)
    w = np.vstack([rng.random((2000, 2)), grid_points(7)])
    v = b.hinv1(w)
    np.testing.assert_allclose(b.hfunc1(np.column_stack([w[:, 0], v])), w[:, 1], atol=1e-9)
    u = b.hinv2(w)
    np.testing.assert_allclose(b.hfunc2(np.column_stack([u, w[:, 1]])), w[:, 0], atol=1e-9)
    assert np.all((v >= 0) & (v <= 1) & (u >= 0) & (u <= 1))


def test_fit_recovers_gaussian(gauss_fit):
    _, b = gauss_fit
    v = gaussian(20000, 123)
    # true mean log-density of the Gaussian copula with rho = 0.6: -log(1 - 0.36) / 2 = 0.223
    assert b.logpdf(v).mean() == pytest.approx(0.2231, abs=0.02)
    assert 5 < b.edf < 40
    assert b.npars == b.edf
    assert b.aic(v) == pytest.approx(-2 * b.loglik(v) + 2 * b.edf)
    assert b.bic(v) == pytest.approx(-2 * b.loglik(v) + np.log(len(v)) * b.edf)


def test_fit_uses_ranks():
    rng = np.random.default_rng(4)
    z = rng.standard_normal((1500, 2))
    z[:, 1] += z[:, 0]
    from scipy.special import ndtr

    raw = ndtr(z / np.array([1.0, np.sqrt(2.0)]))  # uniform margins, but not pseudo-observations
    a = Sink4Bicop.from_data(raw)
    b = Sink4Bicop.from_data(av.to_pseudo_obs(raw))
    np.testing.assert_array_equal(a.parameters, b.parameters)
    assert a.penalty == b.penalty


def test_fit_interleaved_rank_paths_and_ties():
    rng = np.random.default_rng(7)
    base = rng.random((600, 2))
    # repeated rows, exact 0/1 and mixed ranks exercise bucket ties and both grid ends
    ties = np.array(
        [[0.5, 0.5]] * 40
        + [[0.1, 0.9]] * 15
        + [[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]] * 4
        + [[0.2, 0.3]] * 8,
        dtype=float,
    )
    u = np.ascontiguousarray(np.vstack([base, ties]))
    ctl = FitControlsSink4(auto=False, lam=1.0, q=2.0)
    a = Sink4Bicop.from_data(u, ctl)
    s = ctl._to_core()
    direct = _core.Sink4Copula.fit(u, s)
    np.testing.assert_array_equal(a.parameters, np.asarray(direct.parameters))
    assert a.edf == direct.edf
    # On pseudo-observations, rank=True passes through unchanged; rank=False bins the input
    # directly. Both core paths must produce the same fit.
    po = av.to_pseudo_obs(rng.standard_normal((700, 2)) + rng.standard_normal((700, 2)))
    s_rank = ctl._to_core()
    s_no_rank = ctl._to_core()
    s_no_rank.rank = False
    c_rank = _core.Sink4Copula.fit(np.ascontiguousarray(po), s_rank)
    c_no_rank = _core.Sink4Copula.fit(np.ascontiguousarray(po), s_no_rank)
    np.testing.assert_array_equal(np.asarray(c_rank.parameters), np.asarray(c_no_rank.parameters))
    assert c_rank.edf == c_no_rank.edf


def test_loglik_matches_logpdf_sum(gauss_fit):
    _, b = gauss_fit
    v = gaussian(3000, 123)
    assert b.loglik(v) == pytest.approx(float(np.sum(b.logpdf(v))), rel=1e-12, abs=1e-9)
    assert b.loglik(np.zeros((0, 2))) == 0.0


def test_lazy_cdf_concurrent_and_exact(cluster_fit):
    from concurrent.futures import ThreadPoolExecutor

    _, b = cluster_fit
    x = grid_points(7)
    expected = b.cdf(x)
    # Build a fresh state so the lazy Icum table is initialized concurrently.
    fresh = Sink4Bicop.from_dict(json.loads(json.dumps(b.to_dict())))
    with ThreadPoolExecutor(max_workers=4) as ex:
        out = list(ex.map(lambda _: fresh.cdf(x), range(8)))
    for arr in out:
        np.testing.assert_array_equal(arr, expected)


def test_simulate_reproducible(cluster_fit):
    _, b = cluster_fit
    s1 = b.simulate(4000, seeds=[1, 2])
    s2 = b.simulate(4000, seeds=[1, 2])
    s3 = b.sample(4000, seeds=[3])
    np.testing.assert_array_equal(s1, s2)
    assert not np.array_equal(s1, s3)
    assert s1.shape == (4000, 2) and np.all((s1 >= 0) & (s1 <= 1))
    for j in range(2):  # uniform margins: Kolmogorov distance well inside the 1% band
        x = np.sort(s1[:, j])
        ks = np.max(np.abs(x - (np.arange(1, 4001) - 0.5) / 4000))
        assert ks < 1.63 / np.sqrt(4000)
    # samples follow the fitted copula: their log-density is close to the training data's
    u, _ = cluster_fit
    assert b.logpdf(s1).mean() == pytest.approx(b.logpdf(u).mean(), abs=0.1)
    assert b.simulate(0).shape == (0, 2)
    # simulate writes the inverse h-function into the second column in place
    assert s1.flags.c_contiguous and s1.flags.writeable
    rng = np.random.default_rng([1, 2])
    w = rng.random((4000, 2))
    np.testing.assert_array_equal(s1[:, 0], w[:, 0])
    np.testing.assert_array_equal(s1[:, 1], b.hinv1(w))


def test_to_dict_round_trip(cluster_fit):
    _, b = cluster_fit
    d = json.loads(json.dumps(b.to_dict()))
    c = Sink4Bicop.from_dict(d)
    x = grid_points()
    np.testing.assert_array_equal(c.pdf(x), b.pdf(x))  # bit for bit: the scaling is stored
    np.testing.assert_array_equal(c.hinv1(x), b.hinv1(x))
    assert c.penalty == b.penalty and c.edf == b.edf and c.nobs == b.nobs
    assert repr(c) == repr(b)
    # without the scaling vectors the margins are solved again
    d2 = dict(d, scaling=None)
    np.testing.assert_allclose(Sink4Bicop.from_dict(d2).pdf(x), b.pdf(x), rtol=1e-8)
    # tampered scaling falls back to Sinkhorn
    d3 = dict(d, scaling=[[1.0] * 61, [1.0] * 61])
    np.testing.assert_allclose(Sink4Bicop.from_dict(d3).pdf(x), b.pdf(x), rtol=1e-8)
    with pytest.raises(ValueError, match="family"):
        Sink4Bicop.from_dict(dict(d, family="atoms8"))
    with pytest.raises(ValueError):
        Sink4Bicop.from_dict({k: v for k, v in d.items() if k != "parameters"})
    for bad_sc in ([[1.0] * 61], [[1.0] * 61, [1.0] * 60], [[float("nan")] * 61, [1.0] * 61]):
        with pytest.raises(ValueError):
            Sink4Bicop.from_dict(dict(d, scaling=bad_sc))
    with pytest.raises(ValueError):
        Sink4Bicop.from_dict(dict(d, fit=[]))


def test_parameters_constructor_and_independence():
    ind = Sink4Bicop()
    x = grid_points()
    np.testing.assert_allclose(ind.pdf(x), 1.0, rtol=1e-12)
    np.testing.assert_allclose(ind.cdf(x), x[:, 0] * x[:, 1], atol=1e-12)
    assert ind.penalty is None and np.isnan(ind.edf) and ind.npars == 152
    assert "not fitted" in repr(ind)
    d = json.loads(json.dumps(ind.to_dict()))
    assert d["fit"] is None
    phi = np.zeros(152)
    phi[1] = 0.4
    phi[150] = 0.2
    c = Sink4Bicop(parameters=phi)
    np.testing.assert_array_equal(c.parameters, phi)
    assert c.theta.shape == (12, 12) and c.gamma.shape == (8,)
    assert c.margin_error < 1e-9
    np.testing.assert_allclose(Sink4Bicop.from_dict(c.to_dict()).pdf(x), c.pdf(x), rtol=0, atol=0)
    with pytest.raises(ValueError, match="152"):
        Sink4Bicop(parameters=np.zeros(151))
    with pytest.raises(ValueError, match="finite"):
        Sink4Bicop(parameters=np.full(152, np.nan))


# ---- input contract ----------------------------------------------------------------------------
BAD = [np.nan, np.inf, -np.inf, -0.5, 1.5]


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("col", [0, 1])
def test_fit_rejects_bad_input(bad, col):
    u = gaussian(200, 1)
    u[17, col] = bad
    with pytest.raises(ValueError):
        Sink4Bicop.from_data(u)
    with pytest.raises(ValueError):  # the C++ boundary checks too
        _core.Sink4Copula.fit(u, FitControlsSink4()._to_core())


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("fn", ["pdf", "logpdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2"])
def test_evaluators_reject_bad_input(gauss_fit, fn, bad):
    _, b = gauss_fit
    x = np.array([[0.2, 0.3], [0.5, 0.5]])
    x[1, 1] = bad
    with pytest.raises(ValueError):
        getattr(b, fn)(x)
    with pytest.raises(ValueError):
        getattr(b._c, fn)(x)


def test_boundary_values_and_empty_input(gauss_fit):
    _, b = gauss_fit
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.0], [1.0, 0.5]])
    for fn in ("pdf", "logpdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2"):
        assert np.all(np.isfinite(getattr(b, fn)(x))), fn
        assert getattr(b, fn)(np.zeros((0, 2))).shape == (0,)
    u = gaussian(500, 2)
    u[:5] = [[0, 0], [1, 1], [0, 1], [1, 0], [0.5, 1]]
    assert np.isfinite(Sink4Bicop.from_data(u).edf)  # exact 0 and 1 are valid input
    with pytest.raises(ValueError, match="at least 2"):
        Sink4Bicop.from_data(np.zeros((0, 2)))
    with pytest.raises(ValueError, match="at least 2"):
        Sink4Bicop.from_data(np.array([[0.3, 0.4]]))
    with pytest.raises(ValueError, match="columns"):
        Sink4Bicop.from_data(np.random.default_rng(0).random((10, 3)))
    with pytest.raises(ValueError):
        b.simulate(-1)


def test_controls():
    with pytest.raises(ValueError, match="auto=False"):
        FitControlsSink4(lam=1.0)._to_core()
    with pytest.raises(ValueError, match="non-negative"):
        FitControlsSink4(auto=False, lam=-1.0)._to_core()
    with pytest.raises(ValueError, match="non-negative"):
        FitControlsSink4(auto=False, q=float("nan"))._to_core()
    with pytest.raises(ValueError, match="num_threads"):
        FitControlsSink4(num_threads=-1)._to_core()
    u = three_clusters(1500, 3)
    noat = Sink4Bicop.from_data(u, FitControlsSink4(auto=False, atoms=False))
    assert np.all(np.abs(noat.gamma) < 1e-9)


# ---- fit_auto penalty choice on fixed seeds ------------------------------------------------------
def test_fit_auto_penalty_choice(cluster_fit):
    assert Sink4Bicop.from_data(gaussian(3000, 11)).penalty == (3.0, 4.0)  # smooth: smoothest
    assert cluster_fit[1].penalty == (0.3, 2.0)  # three tight clusters: most flexible


def test_threads_do_not_change_the_fit():
    u = three_clusters(2000, 8)
    one = Sink4Bicop.from_data(u, FitControlsSink4(num_threads=1))
    many = Sink4Bicop.from_data(u, FitControlsSink4(num_threads=0))
    np.testing.assert_array_equal(one.parameters, many.parameters)
    fixed1 = Sink4Bicop.from_data(u, FitControlsSink4(auto=False, num_threads=1))
    fixed4 = Sink4Bicop.from_data(u, FitControlsSink4(auto=False, num_threads=4))
    np.testing.assert_array_equal(fixed1.parameters, fixed4.parameters)


def test_generic_and_avx2_kernels_agree():
    start = av.kernel_name()
    u = three_clusters(2000, 9)
    try:
        assert _core.set_kernels("generic")
        g = Sink4Bicop.from_data(u, FitControlsSink4(auto=False, lam=1.0, q=3.0))
        if not _core.set_kernels("avx2"):
            pytest.skip("no AVX2 on this CPU")
        a = Sink4Bicop.from_data(u, FitControlsSink4(auto=False, lam=1.0, q=3.0))
    finally:
        _core.set_kernels(start)
    x = grid_points()
    np.testing.assert_allclose(a.logpdf(x), g.logpdf(x), atol=1e-8)


# ---- speed smoke test (generous bounds: shared CI runners, debug-ish builds) --------------------
def test_speed_smoke():
    u = gaussian(100_000, 3)
    t = time.perf_counter()
    b = Sink4Bicop.from_data(u, FitControlsSink4(auto=False))
    t_fit = time.perf_counter() - t
    t = time.perf_counter()
    b.pdf(u)
    b.hinv1(u)
    t_eval = time.perf_counter() - t
    assert t_fit < 2.0, t_fit  # about 6 ms on a desktop CPU
    assert t_eval < 1.0, t_eval  # about 3 ms


# ---- automatic penalty screening / chord warm starts --------------------------------------------
def _bimodal_diag(n, seed):
    rng = np.random.default_rng(seed)
    sign = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    z = rng.standard_normal((n, 2))
    z[:, 0] = 1.5 * sign + z[:, 0]
    z[:, 1] = 1.5 * sign + 0.3 * sign * z[:, 0] + np.sqrt(1 - 0.3**2) * z[:, 1]
    return av.to_pseudo_obs(z)


def test_auto_penalty_screen_matches_reference():
    """The warm-started chord screen plus exact verification picks the same penalised fit as
    fitting all six penalties from zero, including a non-default intermediate winner."""
    u = _bimodal_diag(900, 0)
    f = ref.fit_auto(ref.basis().grid.counts(u))
    b = Sink4Bicop.from_data(u, FitControlsSink4(auto=True, num_threads=1))
    assert b.penalty == f.penalty
    assert b.penalty not in ((3.0, 4.0), (0.3, 2.0))  # an intermediate penalty wins
    assert b.edf == pytest.approx(f.edf, abs=1e-6)
    x = grid_points()
    np.testing.assert_allclose(b.pdf(x), f.copula.pdf(x), rtol=1e-7)
    np.testing.assert_allclose(b.logpdf(u[:50]), np.log(f.copula.pdf(u[:50])), atol=1e-7)
