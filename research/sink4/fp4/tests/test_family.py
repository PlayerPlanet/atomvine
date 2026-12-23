"""sink4 and the grid copula: normalisation, uniform margins, h-functions, FP4 exactness."""

import numpy as np
import pytest
from scipy import integrate

from research.sink4.fp4 import fp4, sink4
from research.sink4.fp4.grid import Grid, GridCopula


def _sample(n, rho=0.6, seed=0, flip=False):
    """Pseudo-observations of a Gaussian pair, optionally mixed with its reflection."""
    from scipy.stats import norm, rankdata

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    if flip:
        z[: n // 2, 1] *= -1
    u = norm.cdf(z)
    return np.column_stack([rankdata(u[:, j]) / (n + 1) for j in range(2)])


@pytest.fixture(scope="module")
def fitted():
    return sink4.fit_data(_sample(2000))


def test_grid_masses_and_partition_of_unity():
    g = Grid()
    assert abs(g.m.sum() - 1) < 1e-15 and abs(g.mt.sum() - 1) < 1e-15
    # the independence copula is the all-ones matrix
    c = GridCopula(g, np.ones((g.M, g.M)))
    uv = np.random.default_rng(0).random((1000, 2))
    assert np.allclose(c.pdf(uv), 1.0)
    assert np.allclose(c.hfunc1(uv), uv[:, 1])
    assert np.allclose(c.hinv2(uv), uv[:, 0])


def test_bump_basis_is_fp4_exact():
    B8 = sink4.bump_matrix(61)
    assert set(np.unique(B8)) == {0.0, 1.0, 4.0, 6.0}
    assert np.array_equal(B8.sum(axis=0), np.full(61, 8.0))  # partition of unity
    q = fp4.quantise_with_scale(B8, 1.0)
    assert np.array_equal(q.dequantise(), B8.astype(np.float32))
    assert fp4.is_exact(B8, "mxfp4")


def test_basis_is_orthonormal_with_zero_mean():
    bs = sink4.basis()
    m = bs.grid.m
    assert np.allclose((bs.E * m) @ bs.E.T, np.eye(bs.Ke), atol=1e-12)
    assert np.abs(bs.E @ m).max() < 1e-12
    # roughness eigenvalues start like Hermite degrees 1, 2, 3
    assert np.allclose(bs.rho[:3], [1, 2, 3], atol=0.1)
    a = bs.atoms
    assert np.allclose(np.einsum("a,kab,b->k", m, a, m), 0, atol=1e-12)
    assert np.allclose(np.einsum("a,kab,b->k", m, a**2, m), 1, atol=1e-12)


def test_counts_equal_the_fp4_gram_gemm_exactly():
    g = Grid()
    rng = np.random.default_rng(1)
    us = rng.random((3000, 3))
    ref = np.array([[g.counts(us[:, [i, j]]) for j in range(3)] for i in range(3)])
    assert ref.sum(axis=(2, 3)).max() == 16 * 3000
    for fmt in ("mxfp4", "nvfp4"):
        got = sink4.gram_counts(us, g, fmt)
        assert np.array_equal(got, ref)
    W = g.soft_onehot(us[:, 0])
    assert set(np.unique(W)) <= {0.0, 1.0, 2.0, 3.0, 4.0}
    assert np.array_equal(W.sum(axis=1), np.full(3000, 4.0))


def test_fit_normalisation_and_margins(fitted):
    c, g = fitted.copula, fitted.basis.grid
    assert abs(fitted.P.sum() - 1) < 1e-12
    assert c.margin_error() < 1e-9
    assert fitted.grad_inf < 1e-6
    # the bilinear density integrates to 1, and to 1 along each axis at arbitrary points
    tot = g.mt @ np.pad(c.D, 1, mode="edge") @ g.mt
    assert abs(tot - 1) < 1e-9
    for x in (1e-5, 0.003, 0.2, 0.5, 0.77, 0.9999):
        brk = list(g.u)
        i1 = integrate.quad(lambda v: c.pdf(np.array([[x, v]]))[0], 0, 1, points=brk, limit=500)[0]
        i2 = integrate.quad(lambda u: c.pdf(np.array([[u, x]]))[0], 0, 1, points=brk, limit=500)[0]
        assert abs(i1 - 1) < 1e-7 and abs(i2 - 1) < 1e-7
    assert np.all(c.D > 0)


def test_h_functions_are_integrals_and_inverses(fitted):
    c, g = fitted.copula, fitted.basis.grid
    rng = np.random.default_rng(2)
    uv = rng.random((2000, 2))
    uv[:50] = uv[:50] * 1e-3  # lower strips
    uv[50:100] = 1 - uv[50:100] * 1e-3
    h1, h2 = c.hfunc1(uv), c.hfunc2(uv)
    assert np.all((h1 >= 0) & (h1 <= 1) & (h2 >= 0) & (h2 <= 1))
    ones = np.column_stack([uv[:, 0], np.ones(len(uv))])
    assert np.allclose(c.hfunc1(ones), 1.0, atol=1e-9)
    assert np.allclose(c.hfunc2(ones[:, ::-1]), 1.0, atol=1e-9)
    for k in range(5):
        u, v = uv[k + 200]
        ref = integrate.quad(lambda t: c.pdf(np.array([[u, t]]))[0], 0, v,
                             points=[x for x in g.u if x < v], limit=500)[0]
        assert abs(ref - h1[k + 200]) < 1e-8
    back1 = c.hinv1(np.column_stack([uv[:, 0], h1]))
    back2 = c.hinv2(np.column_stack([h2, uv[:, 1]]))
    assert np.abs(back1 - uv[:, 1]).max() < 1e-9
    assert np.abs(back2 - uv[:, 0]).max() < 1e-9


def test_sampling_reproduces_the_copula(fitted):
    c = fitted.copula
    s = c.sample(200_000, seed=3)
    assert abs(np.mean(c.logpdf(s)) - np.sum(fitted.P * np.log(c.D))) < 0.01
    # uniform margins of the sample
    for j in range(2):
        hist = np.histogram(s[:, j], bins=20, range=(0, 1))[0] / len(s)
        assert np.abs(hist - 0.05).max() < 0.003


def test_any_parameters_give_a_copula_even_after_fp4_rounding(fitted):
    bs = fitted.basis
    theta4 = fp4.roundtrip(fitted.theta, "nvfp4").astype(np.float64)
    gamma4 = fp4.roundtrip(fitted.gamma, "nvfp4").astype(np.float64)
    assert not np.array_equal(theta4, fitted.theta)
    c = sink4.from_theta(bs, theta4, gamma4)
    assert c.margin_error() < 1e-9 and np.all(c.D > 0)


def test_fp4_hessian_reaches_the_same_optimum():
    """The Hessian only preconditions: FP4 curvature with an fp64 gradient gives the fp64 fit,
    provided the operands are split into enough planes. One plane is too coarse: the margin
    correction (a Schur complement) cancels most of the second-moment matrix and amplifies
    its rounding error, and Newton slows to a crawl."""
    uv = _sample(2000, seed=5, flip=True)
    ref = sink4.fit_data(uv)
    for fmt in ("nvfp4", "mxfp4"):
        f = sink4.fit_data(uv, arith=sink4.Arith(hess=fmt, hess_planes=3), maxit=60)
        assert f.grad_inf < 1e-6
        assert f.iterations <= ref.iterations + 3
        assert abs(f.objective - ref.objective) < 1e-9
        assert np.abs(f.P - ref.P).max() < 1e-7
    one = sink4.fit_data(uv, arith=sink4.Arith(hess="nvfp4", hess_planes=1), maxit=30)
    assert one.grad_inf > 1e-7 and one.iterations == 30 > 2 * ref.iterations


def test_fp4_gradient_is_biased_and_refinement_removes_the_bias():
    uv = _sample(2000, seed=6)
    ref = sink4.fit_data(uv)
    rough = sink4.fit_data(uv, arith=sink4.Arith(grad="nvfp4"))
    assert rough.grad_inf > 1e-5  # the FP4 fixed point is not the optimum
    assert rough.objective < ref.objective - 1e-6
    # a few fp64 gradients at the end
    fine = sink4.fit_data(uv, arith=sink4.Arith(grad="nvfp4", polish=20))
    assert abs(fine.objective - ref.objective) < 1e-9
    # or error feedback: FP4 gradients only, one plane per iteration
    for fmt in ("nvfp4", "mxfp4"):
        fb = sink4.fit_data(uv, arith=sink4.Arith(grad=fmt, feedback=True))
        assert fb.grad_inf < 1e-6
        assert abs(fb.objective - ref.objective) < 1e-9
