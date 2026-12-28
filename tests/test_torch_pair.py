"""Pair-level autograd checks for atomvine.torch."""

import numpy as np
import pytest

import atomvine as av

torch = pytest.importorskip("torch")

from atomvine.torch import (  # noqa: E402
    Bicop,
    hfunc1,
    hfunc2,
    hinv1,
    hinv2,
    log_partition,
    logpdf,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module", params=DEVICES)
def device(request):
    return torch.device(request.param)


def ar1(n, d, rho, seed):
    rng = np.random.default_rng(seed)
    z = np.empty((n, d))
    z[:, 0] = rng.standard_normal(n)
    for j in range(1, d):
        z[:, j] = rho * z[:, j - 1] + np.sqrt(1.0 - rho**2) * rng.standard_normal(n)
    return av.to_pseudo_obs(z)


def corner_grid():
    """Points hugging the corners of the unit square, where the h-functions are hardest."""
    c = np.array([1e-10, 1e-6, 1e-4, 1e-2, 0.2, 0.8, 1 - 1e-2, 1 - 1e-4, 1 - 1e-6, 1 - 1e-10])
    return np.column_stack([np.repeat(c, len(c)), np.tile(c, len(c))])


@pytest.fixture
def single_thread():
    """Tiny tensors on CPU are dominated by thread launch overhead; run these tests on one."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def cpu_data():
    return ar1(4000, 3, 0.6, seed=0)


@pytest.fixture(scope="module")
def cpu_pair(cpu_data):
    return av.Bicop.from_data(cpu_data[:, :2])


@pytest.fixture(scope="module")
def hard_pair():
    """A fitted copula with strong lower-tail dependence."""
    rng = np.random.default_rng(0)
    u1, v, theta = rng.uniform(size=4000), rng.uniform(size=4000), 2.0
    u2 = (u1 ** (-theta) * (v ** (-theta / (1 + theta)) - 1 + v) + 1) ** (-1 / theta)
    from scipy import stats

    x = np.column_stack([stats.norm.ppf(u1), stats.norm.ppf(u2)])
    return av.Bicop.from_data(av.to_pseudo_obs(x))


def test_logpdf_matches_cpu(cpu_data, cpu_pair, device):
    u, b = cpu_data, cpu_pair
    theta = torch.tensor(b.parameters, dtype=torch.float64, device=device, requires_grad=True)
    a = torch.tensor(b.log_normalizer, dtype=torch.float64, device=device)
    got = logpdf(
        torch.tensor(u[:, 0], dtype=torch.float64, device=device),
        torch.tensor(u[:, 1], dtype=torch.float64, device=device),
        theta,
        log_normalizer=a,
    )
    np.testing.assert_allclose(
        got.detach().cpu().numpy(), b.logpdf(u[:, :2]), atol=1e-8, rtol=1e-10
    )


def test_log_partition_matches_cpu(cpu_pair, device):
    b = cpu_pair
    theta = torch.tensor(b.parameters, dtype=torch.float64, device=device)
    assert float(log_partition(theta).cpu()) == pytest.approx(b.log_normalizer, abs=1e-8)


@pytest.mark.parametrize("pair", ["cpu_pair", "hard_pair"])
def test_hfunc_matches_cpu_exact(pair, request, device):
    """The torch quadrature against the CPU's adaptive Gauss-Kronrod path, corners included."""
    b = request.getfixturevalue(pair)
    uv = np.vstack([corner_grid(), ar1(200, 2, 0.6, seed=1)])
    theta = torch.tensor(b.parameters, dtype=torch.float64, device=device)
    u = torch.tensor(uv[:, 0], dtype=torch.float64, device=device)
    v = torch.tensor(uv[:, 1], dtype=torch.float64, device=device)
    np.testing.assert_allclose(
        hfunc1(u, v, theta).cpu().numpy(), b.hfunc1(uv, method="exact"), atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        hfunc2(u, v, theta).cpu().numpy(), b.hfunc2(uv, method="exact"), atol=1e-10, rtol=0
    )


def test_hfunc_is_a_normalised_cdf(cpu_pair, device):
    """h(0 | u) = 0, h(1 | u) = 1, and h increases in the running argument."""
    b = cpu_pair
    theta = torch.tensor(b.parameters, dtype=torch.float64, device=device)
    u = torch.full((5,), 0.3, dtype=torch.float64, device=device)
    assert float(
        hfunc1(u, torch.zeros(5, dtype=torch.float64, device=device), theta).max().cpu()
    ) == pytest.approx(0.0)
    assert float(
        hfunc1(u, torch.ones(5, dtype=torch.float64, device=device), theta).min().cpu()
    ) == pytest.approx(1.0)
    grid = torch.linspace(0.0, 1.0, 101, dtype=torch.float64, device=device)
    h = hfunc1(u[0].expand(101), grid, theta)
    assert bool((h.diff() > 0).all().cpu())


def test_hfunc_chunking_is_exact(cpu_pair, device):
    b = cpu_pair
    theta = torch.tensor(b.parameters, dtype=torch.float64, device=device)
    uv = corner_grid()
    u = torch.tensor(uv[:, 0], dtype=torch.float64, device=device)
    v = torch.tensor(uv[:, 1], dtype=torch.float64, device=device)
    np.testing.assert_allclose(
        hfunc1(u, v, theta, chunk=1).cpu().numpy(),
        hfunc1(u, v, theta).cpu().numpy(),
        atol=1e-14,
        rtol=0,
    )


@pytest.mark.parametrize("pair", ["cpu_pair", "hard_pair"])
def test_hinv_roundtrip(pair, request, single_thread, device):
    b = request.getfixturevalue(pair)
    uv = np.vstack([corner_grid(), ar1(200, 2, 0.6, seed=2)])
    q = np.random.default_rng(5).uniform(1e-6, 1 - 1e-6, len(uv))
    theta = torch.tensor(b.parameters, dtype=torch.float64, device=device)
    u = torch.tensor(uv[:, 0], dtype=torch.float64, device=device)
    v = torch.tensor(uv[:, 1], dtype=torch.float64, device=device)
    qt = torch.tensor(q, dtype=torch.float64, device=device)

    v_back = hinv1(u, qt, theta)
    u_back = hinv2(v, qt, theta)
    # against the torch h-functions, and against the CPU's exact ones
    np.testing.assert_allclose(hfunc1(u, v_back, theta).cpu().numpy(), q, atol=1e-10, rtol=0)
    np.testing.assert_allclose(hfunc2(u_back, v, theta).cpu().numpy(), q, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        b.hfunc1(np.column_stack([uv[:, 0], v_back.cpu().numpy()]), method="exact"),
        q,
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_allclose(
        b.hfunc2(np.column_stack([u_back.cpu().numpy(), uv[:, 1]]), method="exact"),
        q,
        atol=1e-10,
        rtol=0,
    )


def test_hinv_endpoints(cpu_pair, device):
    b = cpu_pair
    theta = torch.tensor(b.parameters, dtype=torch.float64, device=device)
    u = torch.tensor([0.2, 0.5, 0.9], dtype=torch.float64, device=device)
    zeros = torch.zeros(3, dtype=torch.float64, device=device)
    ones = torch.ones(3, dtype=torch.float64, device=device)
    np.testing.assert_allclose(hinv1(u, zeros, theta).cpu().numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(hinv1(u, ones, theta).cpu().numpy(), 1.0, atol=1e-12)
    np.testing.assert_allclose(hinv2(u, zeros, theta).cpu().numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(hinv2(u, ones, theta).cpu().numpy(), 1.0, atol=1e-12)


def test_hfunc_gradcheck(single_thread, device):
    """Derivative consistency; a cheap rule keeps the finite differences fast."""
    u = torch.tensor([0.263, 0.557, 0.05], dtype=torch.float64, device=device, requires_grad=True)
    v = torch.tensor([0.361, 0.647, 0.95], dtype=torch.float64, device=device, requires_grad=True)
    theta = torch.randn(52, dtype=torch.float64, device=device, requires_grad=True) * 0.05
    for hfunc in (hfunc1, hfunc2):
        assert torch.autograd.gradcheck(
            lambda uu, vv, th, f=hfunc: f(uu, vv, th, n_nodes=8).sum(),
            (u, v, theta),
            eps=1e-6,
            atol=1e-7,
            rtol=1e-5,
        )


def test_hinv_gradcheck(single_thread, device):
    """The implicit-function gradient, on a cheap rule and a loose solve tolerance."""
    u = torch.tensor([0.263, 0.557], dtype=torch.float64, device=device, requires_grad=True)
    v = torch.tensor([0.361, 0.647], dtype=torch.float64, device=device, requires_grad=True)
    q = torch.tensor([0.3, 0.85], dtype=torch.float64, device=device, requires_grad=True)
    theta = torch.randn(52, dtype=torch.float64, device=device, requires_grad=True) * 0.05
    cheap = {"n_nodes": 8, "tol": 1e-11}
    assert torch.autograd.gradcheck(
        lambda uu, qq, th: hinv1(uu, qq, th, **cheap).sum(),
        (u, q, theta),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda vv, qq, th: hinv2(vv, qq, th, **cheap).sum(),
        (v, q, theta),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )


def test_bicop_wrapper_and_gradcheck(single_thread, device):
    theta = torch.randn(52, dtype=torch.float64, device=device, requires_grad=True) * 0.05
    bicop = Bicop(theta, recompute_normalizer=True)
    u = torch.tensor([0.263, 0.557], dtype=torch.float64, device=device)
    v = torch.tensor([0.361, 0.647], dtype=torch.float64, device=device)
    assert bicop.logpdf(u, v).shape == (2,)
    assert bicop.hfunc1(u, v).shape == (2,)
    assert bicop.hinv1(u, torch.tensor([0.3, 0.6], dtype=torch.float64, device=device)).shape == (
        2,
    )
    assert bicop.hinv2(v, torch.tensor([0.3, 0.6], dtype=torch.float64, device=device)).shape == (
        2,
    )
    assert torch.autograd.gradcheck(
        lambda th: Bicop(th, recompute_normalizer=True).logpdf(u, v).sum(),
        (theta,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_float32_parameters_supported(cpu_pair, device):
    """float32 works with a dtype-aware inverse tolerance and round-trips near 1e-6."""
    theta = torch.tensor(cpu_pair.parameters, dtype=torch.float32, device=device)
    u = torch.tensor(np.linspace(0.05, 0.95, 32), dtype=torch.float32, device=device)
    v = torch.tensor(np.linspace(0.2, 0.8, 32), dtype=torch.float32, device=device)
    assert bool(torch.isfinite(logpdf(u, v, theta)).all().cpu())
    q = torch.linspace(0.05, 0.95, 32, dtype=torch.float32, device=device)
    back = hfunc1(u, hinv1(u, q, theta), theta)
    torch.testing.assert_close(back.cpu(), q.cpu(), atol=2e-5, rtol=0)
    assert bool(torch.isfinite(hfunc2(u, v, theta)).all().cpu())


def test_invalid_parameter_dtype_is_rejected(device):
    for dtype in (torch.int64, torch.float16):
        theta = torch.zeros(52, dtype=dtype, device=device)
        with pytest.raises(ValueError, match="float32 and float64"):
            log_partition(theta)
        with pytest.raises(ValueError, match="float32 and float64"):
            logpdf(torch.full((2,), 0.5, dtype=torch.float64), 0.5, theta)
