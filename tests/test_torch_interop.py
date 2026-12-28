"""Optional torchvinecopulib interop checks (skipped when it is not installed)."""

import numpy as np
import pytest

import atomvine as av

torch = pytest.importorskip("torch")
pytest.importorskip("torchvinecopulib")

from atomvine.torch import Vinecop  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def ar1(n, d, rho=0.7, seed=0):
    rng = np.random.default_rng(seed)
    z = np.empty((n, d))
    z[:, 0] = rng.standard_normal(n)
    for j in range(1, d):
        z[:, j] = rho * z[:, j - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return av.to_pseudo_obs(z)


@pytest.fixture(scope="module")
def fitted():
    u = ar1(1000, 5)
    return u, av.Vinecop.from_data(u)


@pytest.mark.parametrize("device", DEVICES)
def test_to_torchvinecopulib(fitted, device):
    u, vine = fitted
    tv = Vinecop.from_vinecop(vine)
    vc = tv.to_torchvinecopulib(num_step_grid=128, n_obs=len(u))
    if device != "cpu":
        vc = vc.to(device)

    assert vc.is_cop_scale
    assert tuple(vc.matrix.shape) == (5, 5)
    assert int(vc.num_obs) == len(u)

    rows = torch.tensor(u[:64], dtype=torch.float64, device=device)
    got = vc.log_pdf(rows).squeeze(1).cpu().numpy()
    ref = vine.logpdf(u[:64])
    # The exported pair copulas are bilinear grids; interior agreement is tight.
    assert np.mean(np.abs(got - ref)) < 0.1

    rng = np.random.default_rng(3)
    interior = rng.uniform(0.05, 0.95, (128, 5))
    got_int = vc.log_pdf(torch.tensor(interior, dtype=torch.float64, device=device))
    ref_int = vine.logpdf(interior)
    np.testing.assert_allclose(got_int.squeeze(1).cpu().numpy(), ref_int, atol=1e-2, rtol=0)

    samples = vc.sample(num_sample=512, seed=7).cpu().numpy()
    assert samples.shape == (512, 5)
    assert np.all(np.isfinite(samples))
    assert np.all((samples >= 0.0) & (samples <= 1.0))
    # Copula margins are uniform.
    np.testing.assert_allclose(samples.mean(axis=0), 0.5, atol=0.1)


def test_truncated_vine_export(fitted):
    u, _ = fitted
    truncated = av.Vinecop.from_data(ar1(1000, 4), controls=av.FitControlsVinecop(trunc_lvl=2))
    tv = Vinecop.from_vinecop(truncated)
    vc = tv.to_torchvinecopulib(num_step_grid=96, n_obs=len(u))
    rng = np.random.default_rng(4)
    pts = rng.uniform(0.05, 0.95, (64, 4))
    got = vc.log_pdf(torch.tensor(pts, dtype=torch.float64)).squeeze(1).numpy()
    np.testing.assert_allclose(got, truncated.logpdf(pts), atol=2e-2, rtol=0)
