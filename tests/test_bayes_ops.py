"""Optional PPL integrations (PyMC / JAX-NumPyro) and lazy import behaviour."""

import subprocess
import sys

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


@pytest.fixture(scope="module")
def small_vine():
    u = ar1(500, 3, 0.5, 0)
    return av.Vinecop.from_data(
        u, controls=av.FitControlsVinecop(selection_criterion="loglik", num_threads=2)
    )


def test_integration_modules_do_not_import_optional_dependencies():
    code = (
        "import sys\n"
        "import atomvine.pymc, atomvine.numpyro\n"
        "assert 'pymc' not in sys.modules, 'pymc imported eagerly'\n"
        "assert 'pytensor' not in sys.modules, 'pytensor imported eagerly'\n"
        "assert 'jax' not in sys.modules, 'jax imported eagerly'\n"
        "assert 'numpyro' not in sys.modules, 'numpyro imported eagerly'\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_bicop_logpdf_grad_u_only_matches_full(monkeypatch):
    rng = np.random.default_rng(7)
    z = rng.standard_normal((300, 2))
    z[:, 1] = 0.6 * z[:, 0] + 0.8 * z[:, 1]
    b = av.Bicop.from_data(av.to_pseudo_obs(z))
    x = np.ascontiguousarray(np.clip(rng.random((257, 2)), 0.001, 0.999))
    lp_full, gu_full, gt_full = b.logpdf_grad(x)
    assert gt_full.shape == (len(x), 52)

    # Force several chunks to exercise the chunked data-gradient path.
    monkeypatch.setattr("atomvine._bicop._LOGPDF_GRAD_CHUNK", 61)
    lp, gu = b.logpdf_grad(x, wrt_theta=False)
    assert lp.shape == (len(x),) and gu.shape == (len(x), 2)
    np.testing.assert_array_equal(lp, lp_full)
    np.testing.assert_array_equal(gu, gu_full)

    from atomvine._autodiff import copula_logpdf_grad_u

    lp_ad, gu_ad = copula_logpdf_grad_u(b, x)
    np.testing.assert_array_equal(lp_ad, lp_full)
    np.testing.assert_array_equal(gu_ad, gu_full)


def test_pymc_op_logp_grad_and_missing_import_behaviour(small_vine):
    pytest.importorskip("pymc")
    pytensor = pytest.importorskip("pytensor")
    pt = pytest.importorskip("pytensor.tensor")
    from atomvine.pymc import BicopLogpOp, VinecopLogpOp, vinecop_logp

    x = stats.norm.cdf(np.clip(np.random.default_rng(1).standard_normal((20, 3)), -1, 1))
    xs = pt.matrix("u")
    lp_s = vinecop_logp(small_vine, xs, method="table")
    grad_s = pt.grad(lp_s, xs)
    f = pytensor.function([xs], [lp_s, grad_s], mode="FAST_COMPILE")
    lp, gu = f(x)
    lp_ref, gu_ref = small_vine.logpdf_grad(x, method="table", wrt_theta=False)
    np.testing.assert_allclose(lp, lp_ref.sum(), atol=1e-10, rtol=0)
    np.testing.assert_allclose(gu, gu_ref, atol=1e-10, rtol=0)
    assert isinstance(VinecopLogpOp(small_vine), object)

    # Bicop Op works through the same interface and its analytic pair gradient.
    b = av.Bicop.from_data(av.to_pseudo_obs(ar1(1000, 2, 0.5, 2)))
    xb = pt.matrix("ub")
    lb = BicopLogpOp(b)(xb)
    fb = pytensor.function([xb], [lb, pt.grad(lb, xb)], mode="FAST_COMPILE")
    lp_b, gu_b = fb(x[:, :2])
    lp_bref, gu_bref, _ = b.logpdf_grad(x[:, :2])
    np.testing.assert_allclose(lp_b, lp_bref.sum(), atol=1e-10, rtol=0)
    np.testing.assert_allclose(gu_b, gu_bref, atol=1e-8, rtol=1e-8)

    # It also plugs into a PyMC model as a Potential (with a tiny NUTS smoke run).
    pymc = pytest.importorskip("pymc")
    from atomvine.pymc import vinecop_potential

    rng = np.random.default_rng(3)
    obs = np.clip(rng.standard_normal((15, 3)), -1, 1)
    with pymc.Model() as model:
        z = pymc.Normal("z", 0.0, 1.0, shape=(15, 3))
        u = 0.5 + 0.4 * pt.tanh(z + obs)
        vinecop_potential("copula", small_vine, u)
        ip = model.initial_point()
        logp = model.compile_logp()(ip)
        assert np.isfinite(logp)
        idata = pymc.sample(
            draws=5,
            tune=5,
            chains=1,
            cores=1,
            progressbar=False,
            compute_convergence_checks=False,
            random_seed=4,
        )
    assert idata.posterior["z"].shape == (1, 5, 15, 3)


def test_numpyro_jax_logpdf_and_gradient(small_vine):
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    import jax

    jax.config.update("jax_enable_x64", True)
    from atomvine.numpyro import copula_logpdf, vine_logpdf

    x = stats.norm.cdf(np.clip(np.random.default_rng(5).standard_normal((15, 3)), -1, 1))
    f = lambda uu: vine_logpdf(small_vine, uu, method="table")  # noqa: E731
    val = f(jnp.asarray(x))
    lp_ref, gu_ref = small_vine.logpdf_grad(x, method="table", wrt_theta=False)
    np.testing.assert_allclose(float(val), lp_ref.sum(), atol=1e-10, rtol=0)
    grad = jax.grad(f)(jnp.asarray(x))
    np.testing.assert_allclose(np.asarray(grad), gu_ref, atol=1e-10, rtol=0)

    val_jit, grad_jit = jax.jit(jax.value_and_grad(f))(jnp.asarray(x))
    np.testing.assert_allclose(float(val_jit), float(val), atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.asarray(grad_jit), np.asarray(grad), atol=1e-10, rtol=0)
    # Generic alias also accepts a Bicop.
    b = av.Bicop.from_data(av.to_pseudo_obs(ar1(1000, 2, 0.5, 6)))
    val_b = copula_logpdf(b, jnp.asarray(x[:, :2]))
    assert float(val_b) == pytest.approx(b.loglik(x[:, :2]), rel=1e-12, abs=1e-12)
    with pytest.raises(TypeError):
        copula_logpdf(small_vine, jnp.asarray(x[0]))
