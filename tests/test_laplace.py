"""Laplace approximation of the ATOMS8 parameter posterior."""

import numpy as np
import pytest
from scipy import stats

import atomvine as av


def gaussian_pairs(n, rho, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    return stats.norm.cdf(z)


def t4_copula_pairs(n, rho, seed=0):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky([[1, rho], [rho, 1]])
    z = rng.standard_normal((n, 2)) @ L.T
    w = rng.chisquare(4, size=n)
    return stats.t.cdf(z / np.sqrt(w / 4.0)[:, None], 4)


@pytest.fixture(scope="module")
def fitted():
    u = gaussian_pairs(3000, 0.6, seed=0)
    # The fit expects pseudo-observations; copula samples are uniform, but rank transform
    # them as in applications with estimated margins.
    return av.Bicop.from_data(av.to_pseudo_obs(u))


def _ridge(n, penalty=3.0, penalty_power=3.0, atom_weight=1.0, marginal_penalty=1.0):
    deg = np.array([j + k for j in range(9) for k in range(9) if 0 < j + k <= 8], dtype=float)
    w = deg**penalty_power
    marginal = np.array([j == 0 or k == 0 for j in range(9) for k in range(9) if 0 < j + k <= 8])
    w[marginal] *= marginal_penalty
    return 1e-6 + penalty / n * np.concatenate([w, np.full(8, atom_weight)])


def test_log_normalizer_hessian_matches_finite_differences(fitted):
    theta = fitted.parameters.copy()
    H = fitted.log_normalizer_hessian()
    assert H.shape == (52, 52)
    np.testing.assert_allclose(H, H.T, atol=1e-12, rtol=0)
    eps = 1e-5
    Hfd = np.empty_like(H)
    for p in range(52):
        tp, tm = theta.copy(), theta.copy()
        tp[p] += eps
        tm[p] -= eps
        gp = av.Bicop(tp).log_normalizer_grad()
        gm = av.Bicop(tm).log_normalizer_grad()
        Hfd[:, p] = (gp - gm) / (2 * eps)
    np.testing.assert_allclose(H, Hfd, atol=5e-5, rtol=2e-4)
    # Also check the grad against finite differences of log_partition for a few directions.
    for p in (0, 17, 44, 51):
        tp, tm = theta.copy(), theta.copy()
        tp[p] += eps
        tm[p] -= eps
        fd = (av.Bicop(tp).log_normalizer - av.Bicop(tm).log_normalizer) / (2 * eps)
        np.testing.assert_allclose(fitted.log_normalizer_grad()[p], fd, atol=5e-6, rtol=1e-5)


def test_fit_retains_map_hessian_and_nobs(fitted):
    assert fitted.nobs == 3000
    H = fitted.hessian
    assert H.shape == (52, 52)
    np.testing.assert_allclose(H, H.T, atol=1e-12, rtol=0)
    H_expected = fitted.log_normalizer_hessian() + 2.0 * np.diag(_ridge(3000))
    # The solver's Newton Hessian uses float32 kernels; it agrees closely with the double
    # analytic Hessian plus the Gaussian-prior term.
    np.testing.assert_allclose(H, H_expected, atol=1e-4, rtol=1e-4)
    assert np.linalg.eigvalsh(H)[0] > 0

    with pytest.raises(ValueError):
        _ = av.Bicop(fitted.parameters).hessian
    # Penalty-free fit has only the tiny fixed ridge.
    b0 = av.Bicop.from_data(
        av.to_pseudo_obs(gaussian_pairs(1500, 0.4, seed=1)),
        controls=av.FitControlsBicop(penalty=0.0),
    )
    np.testing.assert_allclose(
        b0.hessian,
        b0.log_normalizer_hessian() + 2.0 * np.diag(_ridge(1500, penalty=0.0)),
        atol=1e-4,
        rtol=1e-4,
    )


def test_laplace_posterior_api(fitted):
    post = fitted.laplace()
    assert isinstance(post, av.LaplacePosterior)
    assert post.nobs == fitted.nobs
    np.testing.assert_allclose(post.mean, fitted.parameters)
    assert post.covariance.shape == (52, 52)
    np.testing.assert_allclose(post.covariance, post.covariance.T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(post.precision, post.precision.T, atol=1e-10, rtol=0)
    np.testing.assert_allclose(post.precision @ post.covariance, np.eye(52), atol=1e-9, rtol=0)
    np.testing.assert_allclose(fitted.posterior_covariance, post.covariance)
    assert np.all(np.isfinite(post.standard_error)) and np.all(post.standard_error > 0)
    assert np.min(np.linalg.eigvalsh(post.covariance)) > 0
    corr = post.correlation
    np.testing.assert_allclose(np.diag(corr), 1.0)
    assert np.max(np.abs(corr)) <= 1.0 + 1e-12

    lo, hi = post.credible_interval(0.95)
    assert lo.shape == hi.shape == (52,)
    assert np.all(lo < post.mean) and np.all(post.mean < hi)
    lo2, hi2 = post.credible_interval(0.99)
    assert np.all(hi2 - lo2 > hi - lo)
    with pytest.raises(ValueError):
        post.credible_interval(1.0)

    draws = post.sample(6, seeds=[4])
    assert draws.shape == (6, 52) and np.all(np.isfinite(draws))
    np.testing.assert_allclose(draws, post.sample(6, seeds=[4]))
    with pytest.raises(ValueError):
        post.sample(0)
    bicops = post.draw_bicops(2, seeds=[5])
    assert len(bicops) == 2 and all(isinstance(b, av.Bicop) for b in bicops)

    u = np.array([[0.2, 0.7], [0.8, 0.3], [0.5, 0.5]])
    lpt, hpt = post.logpdf_bands(u, level=0.9, n_draws=40, seeds=[6])
    assert lpt.shape == hpt.shape == (3,) and np.all(lpt <= hpt)
    blo, bhi = post.band(lambda b: float(b.logpdf(u[:1])[0]), level=0.9, n_draws=40, seeds=[7])
    assert np.isscalar(blo) or np.ndim(blo) == 0
    assert float(blo) <= float(bhi)
    with pytest.raises(ValueError):
        post.band(lambda b: 0.0, level=1.5)


def test_logpdf_bands_blocking_matches_direct_quantiles(fitted, monkeypatch):
    post = fitted.laplace()
    u = np.random.default_rng(21).random((37, 2))
    draws = post.sample(15, seeds=[8])
    values = np.empty((len(draws), len(u)))
    for k, theta in enumerate(draws):
        values[k] = av.Bicop(theta).logpdf(u)
    q = [(1.0 - 0.9) / 2.0, 1.0 - (1.0 - 0.9) / 2.0]
    lo_ref, hi_ref = np.quantile(values.copy(), q, axis=0)

    # Force several point blocks (target 10 rows per block) to exercise the blocked path.
    monkeypatch.setattr("atomvine._laplace._BAND_BLOCK_BYTES", 15 * 8 * 10)
    lo, hi = post.logpdf_bands(u, level=0.9, n_draws=15, seeds=[8])
    np.testing.assert_allclose(lo, lo_ref, rtol=0, atol=1e-14)
    np.testing.assert_allclose(hi, hi_ref, rtol=0, atol=1e-14)


def test_laplace_serialisation_roundtrip(fitted):
    d = fitted.to_dict()
    assert "hessian" in d and d["nobs"] == fitted.nobs
    b2 = av.Bicop.from_dict(d)
    np.testing.assert_allclose(b2.hessian, fitted.hessian)
    assert b2.nobs == fitted.nobs
    np.testing.assert_allclose(b2.laplace().covariance, fitted.laplace().covariance)

    old = av.Bicop(fitted.parameters, fitted.log_normalizer)
    with pytest.raises(ValueError):
        old.laplace()
    # Older dictionaries without Hessian still load.
    legacy = {k: v for k, v in d.items() if k not in ("hessian", "nobs")}
    b3 = av.Bicop.from_dict(legacy)
    assert b3.nobs == 0
    with pytest.raises(ValueError):
        b3.laplace()


def test_laplace_credible_intervals_cover_truth_on_simulated_data():
    # Use a large-sample fit as the true copula, simulate from it and check that the MAP
    # parameter lies inside most marginal 95% Laplace intervals.
    truth = av.Bicop.from_data(av.to_pseudo_obs(t4_copula_pairs(20_000, 0.7, seed=2)))
    u = truth.simulate(1500, seeds=[3])
    b = av.Bicop.from_data(u)
    post = b.laplace()
    lo, hi = post.credible_interval(0.95)
    covered = (lo <= truth.parameters) & (truth.parameters <= hi)
    assert np.mean(covered) >= 0.8
    err = b.parameters - truth.parameters
    z = np.abs(err) / post.standard_error
    assert np.median(z) < 1.5
    # The posterior standard errors are finite and positive in every direction.
    assert np.all(np.isfinite(post.standard_error)) and np.all(post.standard_error > 0)
