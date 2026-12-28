"""Vine-level log-likelihood gradients against finite differences."""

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


def interior_points(n, d, seed):
    """Points away from the corners, where finite differences are well conditioned."""
    z = np.random.default_rng(seed).standard_normal((n, d))
    return stats.norm.cdf(np.clip(z, -1.2, 1.2))


@pytest.fixture(scope="module")
def vine3():
    u = ar1(400, 3, 0.6, 0)
    return av.Vinecop.from_data(
        u, controls=av.FitControlsVinecop(selection_criterion="loglik", num_threads=2)
    )


@pytest.fixture(scope="module")
def vine4():
    u = ar1(400, 4, 0.5, 2)
    return av.Vinecop.from_data(
        u, controls=av.FitControlsVinecop(selection_criterion="loglik", num_threads=2)
    )


@pytest.fixture(scope="module")
def vine4_trunc():
    u = ar1(400, 4, 0.6, 3)
    return av.Vinecop.from_data(
        u,
        controls=av.FitControlsVinecop(trunc_lvl=1, selection_criterion="loglik", num_threads=2),
    )


@pytest.fixture(scope="module")
def vine5():
    u = ar1(500, 5, 0.5, 4)
    return av.Vinecop.from_data(
        u, controls=av.FitControlsVinecop(selection_criterion="loglik", num_threads=2)
    )


def _matrix_edge_dict_index(v, t, e):
    """Index of the matrix-order edge (t, e) in v.to_dict()['trees'][t]."""
    M = v.matrix
    d = v.dim
    x = int(M[d - 1 - e, e]) - 1
    y = int(M[t, e]) - 1
    cond = tuple(sorted(int(M[r, e]) - 1 for r in range(t)))
    trees = v.to_dict()["trees"][t]
    matches = [
        k
        for k, ed in enumerate(trees)
        if {ed["var_a"], ed["var_b"]} == {x, y} and tuple(sorted(ed["conditioning"])) == cond
    ]
    assert len(matches) == 1
    return matches[0]


def _perturbed_vine(v, t, e, theta):
    """Same structure and other pairs, with pair (t, e) set to theta (A(theta) recomputed)."""
    d = v.to_dict()
    k = _matrix_edge_dict_index(v, t, e)
    trees = [[dict(ed, pair_copula=dict(ed["pair_copula"])) for ed in tree] for tree in d["trees"]]
    trees[t][k]["pair_copula"] = av.Bicop(theta).to_dict()
    d["trees"] = trees
    return av.Vinecop.from_dict(d)


def _assert_param_fd(v, x, grad, edges, params, eps=2e-5, atol=2e-5, rtol=1e-4):
    for t, e in edges:
        theta = v.get_pair_copula(t, e).parameters
        idxs = range(52) if params is None else params
        for p in idxs:
            tp, tm = theta.copy(), theta.copy()
            tp[p] += eps
            tm[p] -= eps
            fd = (
                _perturbed_vine(v, t, e, tp).loglik(x) - _perturbed_vine(v, t, e, tm).loglik(x)
            ) / (2 * eps)
            np.testing.assert_allclose(
                grad[t][e, p], fd, atol=atol, rtol=rtol, err_msg=f"({t},{e},{p})"
            )


def test_loglik_grad_shapes_values_and_threads(vine4):
    x = interior_points(12, 4, 10)
    lp, grad = vine4.loglik_grad(x)
    assert isinstance(lp, float)
    np.testing.assert_allclose(lp, vine4.loglik(x), rtol=1e-9, atol=1e-8)
    assert isinstance(grad, list) and len(grad) == vine4.dim - 1
    for t, g in enumerate(grad):
        assert isinstance(g, np.ndarray)
        assert g.shape == (vine4.dim - 1 - t, av.NPARS)
        assert g.dtype == np.float64
        assert np.all(np.isfinite(g))
        for e in range(g.shape[0]):
            if vine4.get_pair_copula(t, e).is_independence:
                assert np.all(g[e] == 0.0)
            else:
                assert np.any(g[e] != 0.0)

    # Multiple blocks and threads must not change the result.
    xb = interior_points(600, 3, 11)
    vine = av.Vinecop.from_data(
        ar1(400, 3, 0.5, 12),
        controls=av.FitControlsVinecop(selection_criterion="loglik", num_threads=2),
    )
    lp1, g1, gu1 = vine.loglik_grad(xb, num_threads=1, wrt_data=True)
    lp2, g2, gu2 = vine.loglik_grad(xb, num_threads=3, wrt_data=True)
    assert lp1 == pytest.approx(lp2, rel=0, abs=1e-12)
    for a, b in zip(g1, g2, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    np.testing.assert_allclose(gu1, gu2, atol=1e-12, rtol=0)
    assert gu1.shape == (xb.shape[0], vine.dim) and gu1.dtype == np.float64


@pytest.mark.parametrize("name", ["vine3", "vine4_trunc", "vine5"])
def test_data_gradient_finite_differences(request, name):
    v = request.getfixturevalue(name)
    d = v.dim
    x = interior_points(6, d, 20 + d)
    lp, _, gu = v.loglik_grad(x, wrt_data=True)
    np.testing.assert_allclose(lp, v.loglik(x), rtol=1e-9, atol=1e-8)
    assert gu.shape == x.shape and gu.dtype == np.float64
    eps = 1e-6
    for i in range(x.shape[0]):
        for j in range(d):
            xp, xm = x.copy(), x.copy()
            h = eps * min(x[i, j], 1.0 - x[i, j])
            xp[i, j] += h
            xm[i, j] -= h
            fd = (v.loglik(xp) - v.loglik(xm)) / (2 * h)
            np.testing.assert_allclose(gu[i, j], fd, rtol=2e-4, atol=2e-5, err_msg=f"{i},{j}")


def test_parameter_gradient_full_finite_differences(vine3):
    x = interior_points(5, 3, 30)
    lp, grad = vine3.loglik_grad(x)
    np.testing.assert_allclose(lp, vine3.loglik(x), rtol=1e-9, atol=1e-8)
    edges = [(t, e) for t in range(vine3.dim - 1) for e in range(vine3.dim - 1 - t)]
    _assert_param_fd(vine3, x, grad, edges, params=None)


def test_parameter_gradient_truncated_finite_differences(vine4_trunc):
    x = interior_points(5, 4, 31)
    lp, grad = vine4_trunc.loglik_grad(x)
    np.testing.assert_allclose(lp, vine4_trunc.loglik(x), rtol=1e-9, atol=1e-8)
    assert len(grad) == 3
    assert np.all(grad[1] == 0.0)
    assert np.all(grad[2] == 0.0)
    _assert_param_fd(vine4_trunc, x, grad, edges=[(0, 0), (0, 1), (0, 2)], params=None)


def test_parameter_gradient_d5_selected_finite_differences(vine5):
    x = interior_points(4, 5, 32)
    lp, grad = vine5.loglik_grad(x)
    np.testing.assert_allclose(lp, vine5.loglik(x), rtol=1e-9, atol=1e-8)
    edges = [(t, 0) for t in range(vine5.dim - 1)]
    _assert_param_fd(vine5, x, grad, edges, params=[0, 15, 30, 51], atol=5e-5, rtol=2e-4)


def test_parameter_gradient_matrix_order_with_swapped_edges():
    # This fitted model has core tree order different from the matrix order and swapped views.
    rng = np.random.default_rng(1)
    d, n = 4, 200
    A = rng.normal(size=(d, 2))
    z = rng.normal(size=(n, 2)) @ A.T + 0.5 * rng.normal(size=(n, d))
    u = av.to_pseudo_obs(stats.t.cdf(z, 3))
    v = av.Vinecop.from_data(
        u, controls=av.FitControlsVinecop(selection_criterion="loglik", num_threads=2)
    )
    M = v.matrix
    trees = v.to_dict()["trees"]
    nontrivial = False
    for t in range(d - 1):
        for e in range(d - 1 - t):
            k = _matrix_edge_dict_index(v, t, e)
            x = int(M[d - 1 - e, e]) - 1
            y = int(M[t, e]) - 1
            ed = trees[t][k]
            if k != e or (x, y) != (ed["var_a"], ed["var_b"]):
                nontrivial = True
    assert nontrivial

    x = interior_points(5, d, 33)
    lp, grad = v.loglik_grad(x)
    np.testing.assert_allclose(lp, v.loglik(x), rtol=1e-9, atol=1e-8)
    edges = [(t, e) for t in range(d - 1) for e in range(d - 1 - t)]
    _assert_param_fd(v, x, grad, edges, params=[0, 20, 51], atol=5e-5, rtol=2e-4)


def test_independence_edge(vine4):
    d = vine4.to_dict()
    k = _matrix_edge_dict_index(vine4, 0, 0)
    d["trees"][0][k]["pair_copula"] = av.Bicop(np.zeros(av.NPARS)).to_dict()
    v = av.Vinecop.from_dict(d)
    assert v.get_pair_copula(0, 0).is_independence
    assert v.npars == 52 * sum(not pc.is_independence for tree in v.pair_copulas for pc in tree)

    x = interior_points(8, 4, 40)
    lp, grad, gu = v.loglik_grad(x, wrt_data=True)
    np.testing.assert_allclose(lp, v.loglik(x), rtol=1e-9, atol=1e-8)
    assert np.all(grad[0][0] == 0.0)
    assert np.any(grad[0][1] != 0.0)
    assert np.any(grad[1][0] != 0.0)

    # Data gradients must pass through the identity h-functions of the independent edge.
    eps = 1e-6
    for i in range(x.shape[0]):
        for j in range(4):
            xp, xm = x.copy(), x.copy()
            h = eps * min(x[i, j], 1.0 - x[i, j])
            xp[i, j] += h
            xm[i, j] -= h
            fd = (v.loglik(xp) - v.loglik(xm)) / (2 * h)
            np.testing.assert_allclose(gu[i, j], fd, rtol=2e-4, atol=2e-5, err_msg=f"{i},{j}")

    _assert_param_fd(v, x, grad, edges=[(0, 1), (1, 0)], params=[0, 20, 51])


def test_selected_independence_rows_are_zero():
    rng = np.random.default_rng(7)
    n, d = 1000, 5
    z = rng.standard_normal((n, d))
    z[:, 1] = 0.8 * z[:, 0] + np.sqrt(1 - 0.64) * z[:, 1]
    u = (z.argsort(0).argsort(0) + 1) / (n + 1)
    v = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(num_threads=2))
    assert any(pc.is_independence for tree in v.pair_copulas for pc in tree)
    x = interior_points(5, d, 41)
    lp, grad = v.loglik_grad(x)
    np.testing.assert_allclose(lp, v.loglik(x), rtol=1e-9, atol=1e-8)
    for t, tree in enumerate(v.pair_copulas):
        for e, pc in enumerate(tree):
            if pc.is_independence:
                assert np.all(grad[t][e] == 0.0)
            else:
                assert np.any(grad[t][e] != 0.0)


def test_logpdf_grad_exact_shapes_values_and_finite_differences(vine3):
    x = interior_points(6, 3, 60)
    lp, gu, gt = vine3.logpdf_grad(x)
    assert lp.shape == (6,) and gu.shape == (6, 3) and lp.dtype == np.float64
    np.testing.assert_allclose(lp, vine3.logpdf(x), rtol=1e-9, atol=1e-8)
    assert isinstance(gt, list) and len(gt) == vine3.dim - 1
    lp_lik, gt_lik = vine3.loglik_grad(x)
    assert lp_lik == pytest.approx(float(lp.sum()), rel=0, abs=1e-12)
    for a, b in zip(gt, gt_lik, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)

    # Per-row data gradient against finite differences.
    eps = 1e-6
    for i in range(x.shape[0]):
        for j in range(3):
            h = eps * min(x[i, j], 1.0 - x[i, j])
            xp, xm = x.copy(), x.copy()
            xp[i, j] += h
            xm[i, j] -= h
            fd = (vine3.logpdf(xp)[i] - vine3.logpdf(xm)[i]) / (2 * h)
            np.testing.assert_allclose(gu[i, j], fd, rtol=2e-4, atol=2e-5, err_msg=f"{i},{j}")

    # Parameter gradient matches finite differences of logpdf too (subset of params).
    _, _, gt3 = vine3.logpdf_grad(x[:3])
    edges = [(t, e) for t in range(vine3.dim - 1) for e in range(vine3.dim - 1 - t)]
    _assert_param_fd(vine3, x[:3], gt3, edges, params=[0, 20, 51], atol=5e-5, rtol=2e-4)


@pytest.mark.parametrize("name", ["vine3", "vine4_trunc", "vine5"])
def test_logpdf_grad_table_matches_logpdf_exact_and_finite_differences(request, name):
    v = request.getfixturevalue(name)
    d = v.dim
    x = interior_points(6, d, 70 + d)
    lp, gu = v.logpdf_grad(x, method="table", wrt_theta=False)
    assert lp.shape == (6,) and gu.shape == x.shape
    assert lp.dtype == np.float64 and gu.dtype == np.float64
    # The table path differentiates exactly the forward pass of Vinecop.logpdf.
    np.testing.assert_allclose(lp, v.logpdf(x), rtol=0, atol=1e-12)
    lpe, gue = v.logpdf_grad(x, method="exact", wrt_theta=False)
    np.testing.assert_allclose(lp, lpe, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gu, gue, rtol=1e-5, atol=1e-5)

    eps = 1e-6
    for i in range(min(2, len(x))):
        for j in range(d):
            h = eps * min(x[i, j], 1.0 - x[i, j])
            xp, xm = x.copy(), x.copy()
            xp[i, j] += h
            xm[i, j] -= h
            fd = (v.logpdf(xp)[i] - v.logpdf(xm)[i]) / (2 * h)
            np.testing.assert_allclose(gu[i, j], fd, rtol=5e-4, atol=5e-5, err_msg=f"{i},{j}")

    lp2, gu2 = v.logpdf_grad(x, num_threads=3, method="table", wrt_theta=False)
    np.testing.assert_allclose(lp, lp2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(gu, gu2, atol=1e-12, rtol=0)


def test_logpdf_grad_table_independence_and_truncation(vine4, vine4_trunc):
    # Truncated vine: trees above trunc_lvl are ignored, with exact zero parameter rows.
    x = interior_points(8, 4, 80)
    lp, gu, gt = vine4_trunc.logpdf_grad(x)
    assert lp.shape == (8,) and gu.shape == (8, 4)
    assert len(gt) == 3 and np.all(gt[1] == 0.0) and np.all(gt[2] == 0.0)
    lpt, gut = vine4_trunc.logpdf_grad(x, method="table", wrt_theta=False)
    np.testing.assert_allclose(lpt, vine4_trunc.logpdf(x), atol=1e-12, rtol=0)
    np.testing.assert_allclose(gut, gu, rtol=1e-5, atol=1e-5)

    # Replace one edge by independence; its h-functions are the identity, so gradients
    # must still pass through it to the inputs.
    d = vine4.to_dict()
    k = _matrix_edge_dict_index(vine4, 0, 0)
    d["trees"][0][k]["pair_copula"] = av.Bicop(np.zeros(av.NPARS)).to_dict()
    v = av.Vinecop.from_dict(d)
    assert v.get_pair_copula(0, 0).is_independence
    x = interior_points(5, 4, 81)
    lp, gu, gt = v.logpdf_grad(x)
    np.testing.assert_allclose(lp, v.logpdf(x), rtol=1e-9, atol=1e-8)
    assert np.all(gt[0][0] == 0.0)
    lpt, gut = v.logpdf_grad(x, method="table", wrt_theta=False)
    np.testing.assert_allclose(lpt, v.logpdf(x), atol=1e-12, rtol=0)
    np.testing.assert_allclose(gut, gu, rtol=1e-5, atol=1e-5)
    eps = 1e-6
    for i in range(x.shape[0]):
        for j in range(4):
            h = eps * min(x[i, j], 1.0 - x[i, j])
            xp, xm = x.copy(), x.copy()
            xp[i, j] += h
            xm[i, j] -= h
            fd = (v.logpdf(xp)[i] - v.logpdf(xm)[i]) / (2 * h)
            np.testing.assert_allclose(gut[i, j], fd, rtol=5e-4, atol=5e-5, err_msg=f"{i},{j}")


def test_logpdf_grad_validation(vine3):
    x = interior_points(4, 3, 90)
    with pytest.raises(ValueError):
        vine3.logpdf_grad(x, method="bad")
    with pytest.raises(ValueError):
        vine3.logpdf_grad(x, method="table", wrt_theta=True)
    with pytest.raises(ValueError):
        vine3.logpdf_grad(x, num_threads=-1)
    there = vine3.logpdf_grad(x, method="exact", wrt_theta=False)
    assert len(there) == 2 and there[0].shape == (4,) and there[1].shape == (4, 3)
    lp, gu = vine3.logpdf_grad(np.empty((0, 3)), method="table", wrt_theta=False)
    assert lp.shape == (0,) and gu.shape == (0, 3)
    lp, gu, gt = vine3.logpdf_grad(np.empty((0, 3)))
    assert lp.shape == (0,) and gu.shape == (0, 3)
    assert all(np.all(g == 0.0) for g in gt)


def test_empty_and_invalid_inputs(vine3):
    x = interior_points(4, 3, 50)
    lp, grad, gu = vine3.loglik_grad(np.empty((0, 3)), wrt_data=True)
    assert lp == 0.0
    assert all(np.all(g == 0.0) for g in grad)
    assert gu.shape == (0, 3)

    with pytest.raises(ValueError):
        vine3.loglik_grad(np.full((4, 2), 0.5))
    with pytest.raises(ValueError):
        vine3.loglik_grad(np.full((4, 3), 1.2))
    with pytest.raises(ValueError):
        vine3.loglik_grad(np.full((4, 3), np.nan))
    with pytest.raises(ValueError):
        vine3.loglik_grad(np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        vine3.loglik_grad(x, method="table")
    with pytest.raises(ValueError):
        vine3.loglik_grad(x, num_threads=-1)
