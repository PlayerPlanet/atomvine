import numpy as np
import pytest
from scipy import stats

import atomvine as av


def gaussian_pairs(n, rho, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    return stats.norm.cdf(z)


def gaussian_logc(u, rho):
    z = stats.norm.ppf(u)
    return -0.5 * np.log(1 - rho**2) - (
        rho**2 * (z[:, 0] ** 2 + z[:, 1] ** 2) - 2 * rho * z[:, 0] * z[:, 1]
    ) / (2 * (1 - rho**2))


@pytest.fixture(scope="module")
def fitted():
    u = gaussian_pairs(20_000, 0.6)
    return av.Bicop.from_data(av.to_pseudo_obs(u)), u


def test_kernel_name():
    assert av.kernel_name() in ("avx2", "generic")


def test_independence_default():
    b = av.Bicop()
    u = np.random.default_rng(1).random((100, 2))
    np.testing.assert_allclose(b.pdf(u), 1.0, atol=1e-6)
    np.testing.assert_allclose(b.hfunc1(u), u[:, 1], atol=1e-3)
    assert b.is_independence
    assert b.npars == 0 and av.NPARS == 52


def test_fit_close_to_truth(fitted):
    b, _ = fitted
    ut = gaussian_pairs(20_000, 0.6, seed=99)
    gap = np.mean(gaussian_logc(ut, 0.6)) - np.mean(b.logpdf(ut))
    assert 0 <= gap < 0.01  # KL divergence estimate in nats


def test_density_integrates_to_one(fitted):
    b, _ = fitted
    g = b.density_grid()
    assert abs(g.mean() - 1.0) < 1e-3


def test_hfunc_inverse_roundtrip(fitted):
    b, _ = fitted
    rng = np.random.default_rng(2)
    u = rng.uniform(0.02, 0.98, (500, 2))
    p = b.hfunc1(u)
    back = b.hinv1(np.column_stack([u[:, 0], p]))
    np.testing.assert_allclose(back, u[:, 1], atol=1e-8)
    p2 = b.hfunc2(u)
    back2 = b.hinv2(np.column_stack([p2, u[:, 1]]))
    np.testing.assert_allclose(back2, u[:, 0], atol=1e-8)


def test_hfunc_is_conditional_cdf(fitted):
    # E[h(V | U)] over V ~ C(. | U) should be uniform: check the mean of h on data is 1/2.
    b, u = fitted
    assert abs(np.mean(b.hfunc1(u)) - 0.5) < 0.02


def test_cdf_margins(fitted):
    b, _ = fitted
    x = np.linspace(0.05, 0.95, 7)
    np.testing.assert_allclose(b.cdf(np.column_stack([x, np.ones_like(x)])), x, atol=5e-3)
    np.testing.assert_allclose(b.cdf(np.column_stack([np.ones_like(x), x])), x, atol=5e-3)


def test_simulate_dependence(fitted):
    b, _ = fitted
    s = b.simulate(20_000, seeds=[3])
    tau = stats.kendalltau(s[:, 0], s[:, 1]).statistic
    assert abs(tau - 2 / np.pi * np.arcsin(0.6)) < 0.03
    np.testing.assert_allclose(b.sample(10, seeds=[4]), b.simulate(10, seeds=[4]))


def test_roundtrip_dict(fitted):
    b, _ = fitted
    b2 = av.Bicop.from_dict(b.to_dict())
    u = np.random.default_rng(5).random((50, 2))
    np.testing.assert_allclose(b2.logpdf(u), b.logpdf(u))


def test_tail_atoms_capture_lower_tail():
    # Clayton(3): strong lower-tail dependence; the lower-corner atom weight should dominate.
    rng = np.random.default_rng(6)
    th, n = 3.0, 20_000
    u1, w = rng.random(n), rng.random(n)
    u2 = (u1 ** (-th) * (w ** (-th / (1 + th)) - 1) + 1) ** (-1 / th)
    b = av.Bicop.from_data(av.to_pseudo_obs(np.column_stack([u1, u2])))
    atoms = b.parameters[44:]
    # Lower-tail atoms: Clayton unreflected (0) and Gumbel reflected in both margins (5).
    assert np.argmax(atoms) in (0, 5)


@pytest.mark.parametrize(
    "bad",
    [np.array([[0.5, 1.5]]), np.array([[np.nan, 0.5]]), np.zeros((3, 3))],
)
def test_input_validation(bad):
    with pytest.raises(ValueError):
        av.Bicop().pdf(bad)


def test_aic_bic(fitted):
    b, u = fitted
    assert b.aic(u) == pytest.approx(-2 * b.loglik(u) + 2 * 52)
    assert b.bic(u) > b.aic(u)


def test_penalty_helps_small_samples():
    rng = np.random.default_rng(11)
    z = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=300)
    u = av.to_pseudo_obs(z)
    ut = gaussian_pairs(20_000, 0.5, seed=12)
    truth = np.mean(gaussian_logc(ut, 0.5))
    pen = av.Bicop.from_data(u)
    mle = av.Bicop.from_data(u, controls=av.FitControlsBicop(penalty=0.0))
    kl_pen = truth - np.mean(pen.logpdf(ut))
    kl_mle = truth - np.mean(mle.logpdf(ut))
    assert kl_pen < 0.03
    assert kl_pen < kl_mle


def test_penalty_validation():
    with pytest.raises(ValueError):
        av.FitControlsBicop(penalty=-1.0)._to_core()
