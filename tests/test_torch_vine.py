"""Vine-level autograd checks for atomvine.torch."""

import numpy as np
import pytest

import atomvine as av

torch = pytest.importorskip("torch")

from atomvine.torch import Vinecop  # noqa: E402


def ar1(n, d, rho=0.8, seed=1):
    rng = np.random.default_rng(seed)
    z = np.empty((n, d))
    z[:, 0] = rng.standard_normal(n)
    for j in range(1, d):
        z[:, j] = rho * z[:, j - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return av.to_pseudo_obs(z)


@pytest.fixture
def single_thread():
    """Tiny tensors on CPU are dominated by thread launch overhead; run these tests on one."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def fitted():
    u = ar1(3000, 5)
    return u, av.Vinecop.from_data(u)


@pytest.fixture(scope="module")
def truncated():
    u = ar1(3000, 5)
    controls = av.FitControlsVinecop(trunc_lvl=2)
    return u, av.Vinecop.from_data(u, controls=controls)


def test_logpdf_matches_cpu_with_stored_normalizers(fitted, single_thread):
    """Reusing the fit's normalisers reproduces the fitted CPU object."""
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine, recompute_normalizer=False)
    assert tv.n_edges > 0
    with torch.no_grad():
        got = tv.logpdf(u[:64], checkpoint=False).numpy()
    np.testing.assert_allclose(got, vine.logpdf(u[:64]), atol=1e-10, rtol=0)


def test_logpdf_matches_cpu_by_default(fitted, single_thread):
    """Recomputing A(theta) agrees with the fit to about 1e-7, and stays valid after a change."""
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine)
    with torch.no_grad():
        got = tv.logpdf(u[:64], checkpoint=False).numpy()
    np.testing.assert_allclose(got, vine.logpdf(u[:64]), atol=1e-6, rtol=0)

    with torch.no_grad():
        shifted = tv.parameters.clone()
        shifted[0, 5] += 0.05
        tv.parameters = shifted
        moved = tv.logpdf(u[:64], checkpoint=False).numpy()
    np.testing.assert_allclose(moved, tv.to_vinecop().logpdf(u[:64]), atol=1e-6, rtol=0)


def test_truncated_vine_matches_cpu(truncated, single_thread):
    u, vine = truncated
    assert vine.trunc_lvl == 2
    tv = Vinecop.from_vinecop(vine, recompute_normalizer=False)
    assert tv.trunc_lvl == 2
    with torch.no_grad():
        got = tv.logpdf(u[:64], checkpoint=False).numpy()
    np.testing.assert_allclose(got, vine.logpdf(u[:64]), atol=1e-10, rtol=0)


def test_independence_edges_hold_no_parameters(fitted):
    """Independent edges contribute nothing and are not part of the parameter tensor."""
    _, vine = fitted
    tv = Vinecop.from_vinecop(vine)
    total_edges = sum(len(tree) for tree in vine.to_dict()["trees"][: vine.trunc_lvl])
    assert 0 < tv.n_edges <= total_edges
    assert tv.npars == 52 * tv.n_edges


def test_independent_data_gives_no_parameters(single_thread):
    """A fit that chooses independence everywhere has an empty parameter tensor and zero density."""
    rng = np.random.default_rng(0)
    u = av.to_pseudo_obs(rng.standard_normal((2000, 4)))
    vine = av.Vinecop.from_data(u)
    tv = Vinecop.from_vinecop(vine)
    assert tv.n_edges == 0
    with torch.no_grad():
        assert float(tv.logpdf(u[:32]).abs().max()) == 0.0


def test_shape_validation(fitted):
    _, vine = fitted
    tv = Vinecop.from_vinecop(vine)
    with pytest.raises(ValueError, match="columns"):
        tv.logpdf(torch.rand(4, tv.dim + 1, dtype=torch.float64))


def test_gradients_match_finite_differences(fitted, single_thread):
    """Autograd against central differences, in the data and in the parameters."""
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine)
    data = torch.tensor(u[:4], dtype=torch.float64)
    base = tv.parameters.detach().clone()
    cheap = {"n_nodes": 8, "checkpoint": False}

    tv.parameters = base.clone().requires_grad_(True)
    tv.loglik(data, **cheap).backward()
    grad_theta = tv.parameters.grad.clone()

    def loglik(params=None, rows=None):
        if params is not None:
            tv.parameters = params
        return float(tv.loglik(rows if rows is not None else data, **cheap).detach())

    eps = 1e-6
    for idx in [(0, 3), (0, 0), (tv.n_edges - 1, 51)]:
        plus = loglik(params=_shift(base, idx, +eps))
        minus = loglik(params=_shift(base, idx, -eps))
        assert (plus - minus) / (2 * eps) == pytest.approx(float(grad_theta[idx]), rel=1e-6)

    tv.parameters = base
    rows = data.clone().requires_grad_(True)
    tv.loglik(rows, **cheap).backward()
    grad_u = rows.grad.clone()
    for i, j in [(0, 0), (2, 3)]:
        plus = loglik(rows=_shift(data, (i, j), +eps))
        minus = loglik(rows=_shift(data, (i, j), -eps))
        assert (plus - minus) / (2 * eps) == pytest.approx(float(grad_u[i, j]), rel=1e-6)


def test_checkpointing_matches(fitted, single_thread):
    """Checkpointing changes memory, not values or gradients."""
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine)
    base = tv.parameters.detach().clone()
    cheap = {"n_nodes": 8}

    grads = []
    for checkpoint in (False, True):
        tv.parameters = base.clone().requires_grad_(True)
        rows = torch.tensor(u[:8], dtype=torch.float64, requires_grad=True)
        value = tv.loglik(rows, checkpoint=checkpoint, **cheap)
        value.backward()
        grads.append((value.detach().clone(), rows.grad.clone(), tv.parameters.grad.clone()))

    for a, b in zip(grads[0], grads[1], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


def test_to_vinecop_roundtrip(fitted, single_thread):
    """Exporting to the CPU path keeps the parameters and the density."""
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine, recompute_normalizer=False)
    back = tv.to_vinecop()
    assert back.dim == vine.dim
    assert back.npars == vine.npars
    np.testing.assert_allclose(back.logpdf(u[:32]), vine.logpdf(u[:32]), atol=1e-6, rtol=0)


def _shift(tensor, idx, delta):
    out = tensor.clone()
    out[idx] += delta
    return out
