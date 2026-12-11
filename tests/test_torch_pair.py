"""Pair-level autograd checks for atomvine.torch."""

import numpy as np
import pytest

import atomvine as av

torch = pytest.importorskip("torch")

from atomvine.torch import Bicop, hfunc1, hfunc2, log_partition, logpdf  # noqa: E402


def ar1(n, d, rho, seed):
    rng = np.random.default_rng(seed)
    z = np.empty((n, d))
    z[:, 0] = rng.standard_normal(n)
    for j in range(1, d):
        z[:, j] = rho * z[:, j - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return av.to_pseudo_obs(z)


@pytest.fixture(scope="module")
def cpu_pair():
    u = ar1(4000, 3, 0.6, seed=0)
    return u, av.Bicop.from_data(u[:, :2])


def test_logpdf_matches_cpu(cpu_pair):
    u, b = cpu_pair
    theta = torch.tensor(b.parameters, dtype=torch.float64, requires_grad=True)
    a = torch.tensor(b.log_normalizer, dtype=torch.float64)
    got = logpdf(torch.tensor(u[:, 0]), torch.tensor(u[:, 1]), theta, log_normalizer=a)
    np.testing.assert_allclose(got.detach().numpy(), b.logpdf(u[:, :2]), atol=1e-8, rtol=1e-10)


def test_log_partition_matches_cpu(cpu_pair):
    _, b = cpu_pair
    theta = torch.tensor(b.parameters, dtype=torch.float64)
    assert float(log_partition(theta)) == pytest.approx(b.log_normalizer, abs=1e-8)


def test_hfunc_matches_cpu(cpu_pair):
    u, b = cpu_pair
    theta = torch.tensor(b.parameters, dtype=torch.float64)
    a = torch.tensor(b.log_normalizer, dtype=torch.float64)
    uv = torch.tensor(u[:64], dtype=torch.float64)
    np.testing.assert_allclose(
        hfunc1(uv[:, 0], uv[:, 1], theta, a).detach().numpy(),
        b.hfunc1(u[:64, :2]),
        atol=2e-3,
        rtol=0,
    )
    np.testing.assert_allclose(
        hfunc2(uv[:, 0], uv[:, 1], theta, a).detach().numpy(),
        b.hfunc2(u[:64, :2]),
        atol=2e-3,
        rtol=0,
    )


def test_logpdf_gradcheck():
    u = torch.tensor([0.2, 0.4, 0.7], dtype=torch.float64, requires_grad=True)
    v = torch.tensor([0.3, 0.6, 0.8], dtype=torch.float64, requires_grad=True)
    theta = torch.randn(52, dtype=torch.float64, requires_grad=True) * 0.05
    assert torch.autograd.gradcheck(
        lambda uu, vv, th: logpdf(uu, vv, th).sum(),
        (u, v, theta),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_hfunc_gradcheck():
    u = torch.tensor([0.263, 0.557], dtype=torch.float64, requires_grad=True)
    v = torch.tensor([0.361, 0.647], dtype=torch.float64, requires_grad=True)
    theta = torch.randn(52, dtype=torch.float64, requires_grad=True) * 0.05
    assert torch.autograd.gradcheck(
        lambda uu, vv, th: hfunc1(uu, vv, th, n_grid=64).sum(),
        (u, v, theta),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda uu, vv, th: hfunc2(uu, vv, th, n_grid=64).sum(),
        (u, v, theta),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_bicop_wrapper_and_gradcheck():
    theta = torch.randn(52, dtype=torch.float64, requires_grad=True) * 0.05
    bicop = Bicop(theta, recompute_normalizer=True)
    u = torch.tensor([0.263, 0.557], dtype=torch.float64)
    v = torch.tensor([0.361, 0.647], dtype=torch.float64)
    assert bicop.logpdf(u, v).shape == (2,)
    assert torch.autograd.gradcheck(
        lambda th: Bicop(th, recompute_normalizer=True).logpdf(u, v).sum(),
        (theta,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
