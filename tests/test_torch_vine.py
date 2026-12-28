"""Vine-level autograd checks for atomvine.torch."""

import numpy as np
import pytest

import atomvine as av

torch = pytest.importorskip("torch")

from atomvine.torch import Vinecop  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module", params=DEVICES)
def device(request):
    return torch.device(request.param)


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


@pytest.fixture(scope="module")
def small_fitted():
    u = ar1(800, 3, seed=3)
    return u, av.Vinecop.from_data(u)


def test_logpdf_matches_cpu_with_stored_normalizers(fitted, single_thread, device):
    """Reusing the fit's normalisers reproduces the fitted CPU object."""
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine, device=device, recompute_normalizer=False)
    assert tv.n_edges > 0
    with torch.no_grad():
        got = tv.logpdf(u[:64], checkpoint=False).cpu().numpy()
    np.testing.assert_allclose(got, vine.logpdf(u[:64]), atol=1e-10, rtol=0)


def test_logpdf_matches_cpu_by_default(fitted, single_thread, device):
    """Recomputing A(theta) agrees with the fit to about 1e-7, and stays valid after a change."""
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine, device=device)
    with torch.no_grad():
        got = tv.logpdf(u[:64], checkpoint=False).cpu().numpy()
    np.testing.assert_allclose(got, vine.logpdf(u[:64]), atol=1e-6, rtol=0)

    with torch.no_grad():
        shifted = tv.parameters.clone()
        shifted[0, 5] += 0.05
        tv.parameters = shifted
        moved = tv.logpdf(u[:64], checkpoint=False).cpu().numpy()
    np.testing.assert_allclose(moved, tv.to_vinecop().logpdf(u[:64]), atol=1e-6, rtol=0)


def test_truncated_vine_matches_cpu(truncated, single_thread, device):
    u, vine = truncated
    assert vine.trunc_lvl == 2
    tv = Vinecop.from_vinecop(vine, device=device, recompute_normalizer=False)
    assert tv.trunc_lvl == 2
    with torch.no_grad():
        got = tv.logpdf(u[:64], checkpoint=False).cpu().numpy()
    np.testing.assert_allclose(got, vine.logpdf(u[:64]), atol=1e-12, rtol=0)


def test_independence_edges_hold_no_parameters(fitted, device):
    """Independent edges contribute nothing and are not part of the parameter tensor."""
    _, vine = fitted
    tv = Vinecop.from_vinecop(vine, device=device)
    total_edges = sum(len(tree) for tree in vine.to_dict()["trees"][: vine.trunc_lvl])
    assert 0 < tv.n_edges <= total_edges
    assert tv.npars == 52 * tv.n_edges


def test_independent_data_gives_no_parameters(single_thread, device):
    """A fit that chooses independence everywhere has an empty parameter tensor and zero density."""
    rng = np.random.default_rng(0)
    u = av.to_pseudo_obs(rng.standard_normal((2000, 4)))
    vine = av.Vinecop.from_data(u)
    tv = Vinecop.from_vinecop(vine, device=device)
    assert tv.n_edges == 0
    with torch.no_grad():
        assert float(tv.logpdf(u[:32]).abs().max()) == 0.0


def test_shape_validation(fitted, device):
    _, vine = fitted
    tv = Vinecop.from_vinecop(vine, device=device)
    with pytest.raises(ValueError, match="columns"):
        tv.logpdf(torch.rand(4, tv.dim + 1, dtype=torch.float64, device=device))


def test_gradients_match_finite_differences(fitted, single_thread, device):
    """Autograd against central differences, in the data and in the parameters."""
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine, device=device)
    data = torch.tensor(u[:4], dtype=torch.float64, device=device)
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
        assert (plus - minus) / (2 * eps) == pytest.approx(float(grad_theta[idx].cpu()), rel=1e-6)

    tv.parameters = base
    rows = data.clone().requires_grad_(True)
    tv.loglik(rows, **cheap).backward()
    grad_u = rows.grad.clone()
    for i, j in [(0, 0), (2, 3)]:
        plus = loglik(rows=_shift(data, (i, j), +eps))
        minus = loglik(rows=_shift(data, (i, j), -eps))
        assert (plus - minus) / (2 * eps) == pytest.approx(float(grad_u[i, j].cpu()), rel=1e-6)


def test_checkpointing_matches(fitted, single_thread, device):
    """Checkpointing changes memory, not values or gradients."""
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine, device=device)
    base = tv.parameters.detach().clone()
    cheap = {"n_nodes": 8}

    grads = []
    for checkpoint in (False, True):
        tv.parameters = base.clone().requires_grad_(True)
        rows = torch.tensor(u[:8], dtype=torch.float64, device=device, requires_grad=True)
        value = tv.loglik(rows, checkpoint=checkpoint, **cheap)
        value.backward()
        grads.append((value.detach().clone(), rows.grad.clone(), tv.parameters.grad.clone()))

    for a, b in zip(grads[0], grads[1], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


def test_to_vinecop_roundtrip(fitted, single_thread, device):
    """Exporting to the CPU path keeps the parameters and the density."""
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine, device=device, recompute_normalizer=False)
    back = tv.to_vinecop()
    assert back.dim == vine.dim
    assert back.npars == vine.npars
    np.testing.assert_allclose(back.logpdf(u[:32]), vine.logpdf(u[:32]), atol=1e-6, rtol=0)


@pytest.mark.parametrize("fixture", ["fitted", "truncated"])
def test_rosenblatt_matches_cpu(fixture, request, single_thread, device):
    """Forward and inverse Rosenblatt transforms match the CPU sampling order."""
    u, vine = request.getfixturevalue(fixture)
    tv = Vinecop.from_vinecop(vine, device=device)
    rows = torch.tensor(u[:32], dtype=torch.float64, device=device)
    w = tv.rosenblatt(rows)
    assert bool(((w >= 0) & (w <= 1)).all().cpu())
    np.testing.assert_allclose(w.detach().cpu().numpy(), vine.rosenblatt(u[:32]), atol=1e-8, rtol=0)
    back = tv.inverse_rosenblatt(w.detach())
    np.testing.assert_allclose(
        back.cpu().numpy(), vine.inverse_rosenblatt(vine.rosenblatt(u[:32])), atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(back.cpu().numpy(), u[:32], atol=1e-10, rtol=0)

    w2 = vine.rosenblatt(u[:32])
    np.testing.assert_allclose(
        tv.inverse_rosenblatt(torch.tensor(w2, dtype=torch.float64, device=device)).cpu().numpy(),
        vine.inverse_rosenblatt(w2),
        atol=1e-8,
        rtol=0,
    )


def test_rosenblatt_all_independent_is_identity(single_thread, device):
    rng = np.random.default_rng(0)
    u = av.to_pseudo_obs(rng.standard_normal((1000, 4)))
    vine = av.Vinecop.from_data(u)
    tv = Vinecop.from_vinecop(vine, device=device)
    assert tv.n_edges == 0
    rows = torch.tensor(u[:16], dtype=torch.float64, device=device)
    np.testing.assert_allclose(tv.rosenblatt(rows).cpu().numpy(), u[:16], atol=0, rtol=0)
    w = torch.rand(16, 4, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    w = w.to(device)
    np.testing.assert_allclose(
        tv.inverse_rosenblatt(w).cpu().numpy(), w.cpu().numpy(), atol=0, rtol=0
    )


def test_rosenblatt_gradients(small_fitted, single_thread, device):
    """Autograd through the forward and inverse transforms versus finite differences."""
    u, vine = small_fitted
    tv = Vinecop.from_vinecop(vine, device=device, recompute_normalizer=False)
    assert tv.n_edges > 0
    data = torch.tensor(u[:3], dtype=torch.float64, device=device)
    weight = torch.tensor(
        [[0.7, 1.3, 0.4], [0.2, 0.9, 1.1], [0.5, 0.3, 1.7]],
        dtype=torch.float64,
        device=device,
    )
    base = tv.parameters.detach().clone()
    cheap = {"n_nodes": 8}
    eps = 1e-6

    # Forward transform: autograd in u and theta.
    rows = data.clone().requires_grad_(True)
    tv.parameters = base.clone().requires_grad_(True)
    loss = (tv.rosenblatt(rows, **cheap) * weight).sum()
    loss.backward()
    grad_u = rows.grad.clone()
    grad_theta = tv.parameters.grad.clone()

    def forward_loss(rows_in=None, params=None):
        if params is not None:
            tv.parameters = params
        with torch.no_grad():
            out = tv.rosenblatt(rows_in if rows_in is not None else data, **cheap)
        return float((out * weight).sum())

    for i, j in [(0, 0), (1, 2)]:
        num = (
            forward_loss(rows_in=_shift(data, (i, j), eps))
            - forward_loss(rows_in=_shift(data, (i, j), -eps))
        ) / (2 * eps)
        assert float(grad_u[i, j].cpu()) == pytest.approx(num, rel=1e-5, abs=1e-8)
    for edge in (0, tv.n_edges - 1):
        j = int(grad_theta[edge].abs().argmax().cpu())
        idx = (edge, j)
        num = (
            forward_loss(params=_shift(base, idx, eps))
            - forward_loss(params=_shift(base, idx, -eps))
        ) / (2 * eps)
        assert float(grad_theta[idx].cpu()) == pytest.approx(num, rel=1e-5, abs=1e-8)

    tv.parameters = base
    assert torch.autograd.gradcheck(
        lambda rows_in: (tv.rosenblatt(rows_in, **cheap) * weight[:2]).sum(),
        (data[:2].clone().requires_grad_(True),),
        eps=eps,
        atol=1e-6,
        rtol=1e-4,
    )

    # Inverse transform: implicit-function gradients in w and theta.
    w = tv.rosenblatt(data[:2], **cheap).detach()
    tv.parameters = base.clone().requires_grad_(True)
    w_in = w.clone().requires_grad_(True)
    (tv.inverse_rosenblatt(w_in, **cheap) * weight[:2]).sum().backward()
    grad_w = w_in.grad.clone()
    grad_inv_theta = tv.parameters.grad.clone()

    def inverse_loss(w_in=None, params=None):
        if params is not None:
            tv.parameters = params
        with torch.no_grad():
            out = tv.inverse_rosenblatt(w if w_in is None else w_in, **cheap)
        return float((out * weight[:2]).sum())

    for i, j in [(0, 0), (1, 2)]:
        num = (
            inverse_loss(w_in=_shift(w, (i, j), eps)) - inverse_loss(w_in=_shift(w, (i, j), -eps))
        ) / (2 * eps)
        assert float(grad_w[i, j].cpu()) == pytest.approx(num, rel=1e-5, abs=1e-8)
    for edge in (0, tv.n_edges - 1):
        j = int(grad_inv_theta[edge].abs().argmax().cpu())
        idx = (edge, j)
        num = (
            inverse_loss(params=_shift(base, idx, eps))
            - inverse_loss(params=_shift(base, idx, -eps))
        ) / (2 * eps)
        assert float(grad_inv_theta[idx].cpu()) == pytest.approx(num, rel=1e-5, abs=1e-8)

    tv.parameters = base
    assert torch.autograd.gradcheck(
        lambda ww: (tv.inverse_rosenblatt(ww, **cheap) * weight[:2]).sum(),
        (w.clone().requires_grad_(True),),
        eps=eps,
        atol=1e-6,
        rtol=1e-4,
    )


def test_float32_vine_supported(small_fitted, single_thread, device):
    """A float32 vine evaluates and exports without leaving the dtype's precision."""
    u, vine = small_fitted
    tv = Vinecop.from_vinecop(vine, dtype=torch.float32, device=device, recompute_normalizer=False)
    rows = torch.tensor(u[:8], dtype=torch.float32, device=device)
    with torch.no_grad():
        got = tv.logpdf(rows, n_nodes=8, checkpoint=False)
    np.testing.assert_allclose(got.cpu().numpy(), vine.logpdf(u[:8]), atol=2e-3, rtol=0)
    back = tv.to_vinecop()
    assert back.dim == vine.dim


def test_invalid_dtype_is_rejected(small_fitted, device):
    _, vine = small_fitted
    with pytest.raises(ValueError, match="float32 and float64"):
        Vinecop.from_vinecop(vine, dtype=torch.float16, device=device)


def _shift(tensor, idx, delta):
    out = tensor.clone()
    out[idx] += delta
    return out
