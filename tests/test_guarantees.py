"""Tests backing the statistical guarantees of docs/theory.md.

Exact identities run in milliseconds; simulation-based calibration uses fixed seeds and small
replicate counts. Longer calibration runs are marked ``slow`` (``pytest -m slow``); the full
tables come from benchmarks/guarantees.py.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import atomvine as av
from atomvine import _core
from atomvine import _inference as inf

stats = pytest.importorskip("scipy.stats")


# ----------------------------------------------------------------------------- helpers


def gauss(n, rho, seed):
    z = np.random.default_rng(seed).standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + math.sqrt(1 - rho * rho) * z[:, 1]
    return av.to_pseudo_obs(z)


def clayton(n, theta, seed):
    rng = np.random.default_rng(seed)
    u, w = rng.random(n), rng.random(n)
    v = ((w ** (-theta / (1 + theta)) - 1) * u ** (-theta) + 1) ** (-1 / theta)
    return av.to_pseudo_obs(np.column_stack([u, v]))


def x_shape(n, rho, seed):
    """Equal mixture of Gaussians with correlations +rho and -rho: Kendall's tau = 0."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    s = np.where(rng.random(n) < 0.5, rho, -rho)
    z[:, 1] = s * z[:, 0] + np.sqrt(1 - rho * rho) * z[:, 1]
    return av.to_pseudo_obs(z)


def khoudraji(n, seed, theta=5.0, a=0.4):
    """Non-exchangeable u^(1-a) C_Gumbel(u^a, v)."""
    rng = np.random.default_rng(seed)
    al = 1.0 / theta
    U, E = rng.uniform(0, np.pi, n), rng.exponential(size=n)
    S = (np.sin(al * U) / np.sin(U) ** (1 / al)) * (np.sin((1 - al) * U) / E) ** ((1 - al) / al)
    xy = np.exp(-((rng.exponential(size=(n, 2)) / S[:, None]) ** al))
    u = np.maximum(xy[:, 0] ** (1 / a), rng.random(n) ** (1 / (1 - a)))
    return av.to_pseudo_obs(np.column_stack([u, xy[:, 1]]))


DATA_OPS = {
    "swap": (lambda x: x[:, ::-1], ("swap",)),
    "reflect_u": (lambda x: np.column_stack([1 - x[:, 0], x[:, 1]]), ("reflect_u",)),
    "reflect_v": (lambda x: np.column_stack([x[:, 0], 1 - x[:, 1]]), ("reflect_v",)),
    "rot180": (lambda x: 1 - x, ("reflect_u", "reflect_v")),
}


@pytest.fixture(scope="module")
def clayton_fit():
    u = clayton(2000, 2.0, 3)
    return u, av.Bicop.from_data(u)


# ----------------------------------------------------------------------------- 1. certificate


def test_objective_strictly_convex_everywhere():
    """Cov_theta(phi) is PSD for every theta (exactly, for the discrete log-sum-exp) and the
    ridge is >= 1e-6, so the penalised Hessian is positive definite."""
    rng = np.random.default_rng(0)
    for scale in (0.0, 0.3, 3.0):
        theta = scale * rng.standard_normal(52)
        _, _, cov = inf.model_moments(theta)
        ev = np.linalg.eigvalsh(cov)
        assert ev[0] > -1e-10 * ev[-1]  # PSD up to rounding
    _, _, s0 = inf.model_moments(np.zeros(52))
    assert np.linalg.eigvalsh(s0)[0] > 1e-6  # features linearly independent on the grid
    assert inf.ridge_vector(10, 0.0, 3.0, 1.0).min() == 1e-6


def test_fit_diagnostics_fields(clayton_fit):
    _, b = clayton_fit
    d = b.fit_diagnostics()
    assert d.n == 2000 and d.iterations == b.fit_iterations
    assert d.min_hessian_eigenvalue >= d.strong_convexity * (1 - 1e-9) > 0
    assert d.converged == (d.grad_max <= d.grad_tol)
    assert d.theta_error_bound >= 0 and d.loglik_gap_bound >= 0
    # C++ and float64 gradients agree up to the float32 rounding of the fit
    assert abs(b._c.fit_info.grad_max - d.grad_max) < 1e-5


def test_certificate_bounds_hold():
    """The rigorous bounds contain the distance to the exact minimiser (found by refine)."""
    for u in (gauss(300, 0.6, 1), clayton(3000, 4.0, 2), x_shape(1000, 0.8, 3)):
        b = av.Bicop.from_data(u)
        d0 = b.fit_diagnostics()
        theta0, st = b.parameters.copy(), b._state

        def F(t, st=st):
            a, _, _ = inf.model_moments(t)
            return a - t @ st.mhat + np.sum(st.ridge * t * t)

        f0 = F(theta0)
        d1 = b.refine()
        assert d1.converged and d1.grad_max < 1e-9
        assert np.linalg.norm(b.parameters - theta0) <= d0.theta_error_bound + 1e-12
        assert st.n * (f0 - F(b.parameters)) <= d0.loglik_gap_bound + 1e-9


def test_penalty_zero_nonconvergence_is_reported():
    """Unpenalised fits at small n often stop early; the certificate must say so."""
    u = gauss(50, 0.5, 4)
    b = av.Bicop.from_data(u, av.FitControlsBicop(penalty=0.0))
    d = b.fit_diagnostics()
    assert d.converged == (d.grad_max <= d.grad_tol)
    if not d.converged:
        assert d.loglik_gap_bound > 0


def test_inference_needs_fit_data():
    for b in (av.Bicop(), av.Bicop.from_dict(av.Bicop.from_data(gauss(100, 0.3, 0)).to_dict())):
        with pytest.raises(ValueError, match="fitted"):
            b.fit_diagnostics()
        with pytest.raises(ValueError, match="fitted"):
            b.test_exchangeability()
        with pytest.raises(ValueError):
            b.aic(gauss(10, 0.1, 0), df="edf")


def test_tiny_sample():
    b = av.Bicop.from_data(np.array([[0.2, 0.3], [0.7, 0.6]]))
    d = b.fit_diagnostics()
    assert np.isfinite(d.grad_max) and d.min_hessian_eigenvalue > 0


# ----------------------------------------------------------------------------- 2. edf


def test_edf_definition_and_aic(clayton_fit):
    u, b = clayton_fit
    _, _, cov = inf.model_moments(b.parameters)
    H = cov + np.diag(2 * b._state.ridge)
    edf64 = np.trace(np.linalg.solve(H, cov))
    assert 0 < b.edf < 52
    assert abs(edf64 - b.edf) < 1e-3 * b.edf  # C++ computes it from a float32 Hessian
    ll = b.loglik(u)
    assert b.aic(u) == pytest.approx(-2 * ll + 2 * 52)  # default unchanged
    assert b.aic(u, df="edf") == pytest.approx(-2 * ll + 2 * b.edf)
    assert b.bic(u, df="edf") == pytest.approx(-2 * ll + np.log(len(u)) * b.edf)
    with pytest.raises(ValueError):
        b.aic(u, df="bogus")


def test_edf_grows_with_n_and_shrinks_with_penalty():
    e = [av.Bicop.from_data(clayton(n, 2.0, 5)).edf for n in (200, 2000, 20000)]
    assert e[0] < e[1] < e[2] < 52
    u = clayton(2000, 2.0, 5)
    e3 = av.Bicop.from_data(u).edf
    e30 = av.Bicop.from_data(u, av.FitControlsBicop(penalty=30.0)).edf
    assert e30 < e3


# ----------------------------------------------------------------------------- 4. symmetry (exact)


def test_feature_signed_permutations():
    """phi(h(x)) = S phi(x) for the generators of D4, with S from transform_theta."""
    x = np.random.default_rng(0).random((500, 2))
    x = np.vstack([x, [[1e-9, 0.5], [0.5, 1 - 1e-9], [1e-5, 1e-5]]])
    f = _core.features(np.ascontiguousarray(x))
    for f_data, chain in DATA_OPS.values():
        fh = _core.features(np.ascontiguousarray(f_data(x)))
        S = np.column_stack([inf.apply_chain(np.eye(52)[:, p], chain) for p in range(52)])
        # theta . phi(h(x)) = (S theta) . phi(x) for every theta, i.e. phi(h(x)) = S' phi(x)
        np.testing.assert_allclose(fh, f @ S, atol=1e-10)


def test_model_grid_symmetry():
    """The float32 feature grid is exactly D4-symmetric; the weights are exactly symmetric in
    the swap and to rounding (4e-16 relative) in the reflections."""
    g = inf.grid()
    nq = 48
    P = g.phi.reshape(nq, nq, 52)
    W = g.w.reshape(nq, nq)
    for grid_op, chain in (
        (lambda a: a.transpose(1, 0, 2), ("swap",)),
        (lambda a: a[::-1, :, :], ("reflect_u",)),
    ):
        S = np.column_stack([inf.apply_chain(np.eye(52)[:, p], chain) for p in range(52)])
        assert np.array_equal(grid_op(P), P @ S)
    assert np.array_equal(W, W.T)
    assert np.abs(W - W[::-1, :]).max() < 1e-15 * W.max()


@pytest.mark.parametrize("deg", [0, 90, 180, 270])
def test_rotation_matches_definition(clayton_fit, deg):
    _, b = clayton_fit
    x = np.random.default_rng(1).random((200, 2))
    h = {
        0: lambda x: x,
        90: lambda x: np.column_stack([x[:, 1], 1 - x[:, 0]]),
        180: lambda x: 1 - x,
        270: lambda x: np.column_stack([1 - x[:, 1], x[:, 0]]),
    }[deg]
    r = b.rotated(deg)
    np.testing.assert_allclose(r.logpdf(x), b.logpdf(np.ascontiguousarray(h(x))), atol=1e-9)
    assert r.log_normalizer == b.log_normalizer
    assert abs(_core.PairCopula.log_partition(r.parameters.tolist()) - b.log_normalizer) < 1e-6


def test_rotation_group_laws(clayton_fit):
    _, b = clayton_fit
    t = b.parameters
    np.testing.assert_array_equal(b.rotated(90).rotated(90).rotated(90).rotated(90).parameters, t)
    np.testing.assert_array_equal(b.rotated(90).rotated(90).parameters, b.rotated(180).parameters)
    np.testing.assert_array_equal(
        b.reflected("u1").reflected("u2").parameters, b.rotated(180).parameters
    )
    np.testing.assert_array_equal(b.transposed().transposed().parameters, t)
    x = np.random.default_rng(2).random((100, 2))
    np.testing.assert_allclose(
        b.reflected("u1").logpdf(x), b.logpdf(np.column_stack([1 - x[:, 0], x[:, 1]])), atol=1e-9
    )
    np.testing.assert_allclose(b.transposed().logpdf(x), b.logpdf(x[:, ::-1].copy()), atol=1e-9)
    with pytest.raises(ValueError):
        b.rotated(45)
    with pytest.raises(ValueError):
        b.reflected("x")


def test_rotation_matches_pyvinecopulib_convention():
    pv = pytest.importorskip("pyvinecopulib")
    u = av.to_pseudo_obs(
        pv.Bicop(family=pv.BicopFamily.clayton, parameters=np.array([[3.0]])).sample(
            4000, seeds=[1]
        )
    )
    b = av.Bicop.from_data(u)
    x = np.random.default_rng(3).random((300, 2)) * 0.9 + 0.05
    for deg in (90, 180, 270):
        ref = pv.Bicop(family=pv.BicopFamily.clayton, rotation=deg, parameters=np.array([[3.0]]))
        # the rotated fit tracks the rotated truth as well as the fit tracks the truth
        e0 = np.mean(
            np.abs(
                b.logpdf(x)
                - np.log(
                    pv.Bicop(family=pv.BicopFamily.clayton, parameters=np.array([[3.0]])).pdf(x)
                )
            )
        )
        e1 = np.mean(np.abs(b.rotated(deg).logpdf(x) - np.log(ref.pdf(x))))
        assert e1 < 2 * e0 + 0.05


@pytest.mark.parametrize("op", list(DATA_OPS))
def test_fit_equivariance(op):
    """fit(T data) = T fit(data): exactly for the minimiser (to rounding, after refine) and,
    for the default fit, within the two certificates' error bounds."""
    f_data, chain = DATA_OPS[op]
    u = khoudraji(1500, 8)  # no symmetry at all
    b0, b1 = av.Bicop.from_data(u), av.Bicop.from_data(np.ascontiguousarray(f_data(u)))
    d0, d1 = b0.fit_diagnostics(), b1.fit_diagnostics()
    gap = np.linalg.norm(b1.parameters - inf.apply_chain(b0.parameters, chain))
    assert gap <= d0.theta_error_bound + d1.theta_error_bound + 1e-12
    b0.refine(tol=1e-13)
    b1.refine(tol=1e-13)
    scale = np.abs(b0.parameters).max()
    assert np.abs(b1.parameters - inf.apply_chain(b0.parameters, chain)).max() < 1e-9 * scale


def test_symmetry_constraint_counts():
    assert inf.symmetry_constraints(("swap",)).shape == (14, 52)
    assert inf.symmetry_constraints(("reflect_u", "reflect_v")).shape == (16, 52)
    # a symmetric parameter vector satisfies them
    t = np.random.default_rng(0).standard_normal(52)
    for chain in (("swap",), ("reflect_u", "reflect_v")):
        ts = 0.5 * (t + inf.apply_chain(t, chain))
        L = inf.symmetry_constraints(chain)
        g = inf.grid()
        marg = np.concatenate([(g.ij == 0) | (g.ik == 0), np.zeros(8, bool)])
        assert np.abs(L[:, marg]).max() == 0
        assert np.abs(L @ ts).max() < 1e-12


# ----------------------------------------------------------------------------- 3. Wald


def test_rank_correction_removes_marginal_variance():
    """With pseudo-observations the pure-marginal feature means are not random; the corrected
    scores reflect that (up to the Riemann error of the empirical correction)."""
    u = gauss(3000, 0.5, 9)
    f, psi = inf.rank_corrected_scores(u)
    g = inf.grid()
    marg = np.concatenate([(g.ij == 0) | (g.ik == 0), np.zeros(8, bool)])
    assert psi[:, marg].var(axis=0).max() < 0.05 * f[:, marg].var(axis=0).min()


def test_rank_corrected_scores_subset_and_covariance_consistency():
    u = gauss(600, 0.5, 18)
    u[20:25, 0] = u[20, 0]  # ties exercise the stable ordering / equal-x suffix sums
    u[40:44, 1] = u[40, 1]
    f, psi = inf.rank_corrected_scores(u)
    cols = np.array([1, 5, 9, 17, 33, 40, 44, 51])
    fs, psis = inf.rank_corrected_scores(u, cols)
    np.testing.assert_array_equal(fs, f[:, cols])
    np.testing.assert_allclose(psis, psi[:, cols], rtol=1e-12, atol=1e-11)

    b = av.Bicop.from_data(u)
    psi_c = psi - psi.mean(axis=0)
    _, _, cov = inf.model_moments(b.parameters)
    H = cov + np.diag(2.0 * b._state.ridge)
    Hi = np.linalg.inv(H)
    V = Hi @ (psi_c.T @ psi_c / b._state.n) @ Hi / b._state.n
    V = 0.5 * (V + V.T)
    np.testing.assert_allclose(b.covariance(margins="ranks"), V, rtol=1e-11, atol=1e-12)

    # The symmetry statistic uses the same rank-corrected scores restricted to its columns.
    L = inf._symmetry_rows("exchangeability", 4)
    cols_s = np.flatnonzero(np.any(L != 0, axis=0))
    f_s, psi_s = inf.rank_corrected_scores(u, cols_s)
    X = psi_s @ L[:, cols_s].T
    expected = inf._quadratic_form(L[:, cols_s] @ f_s.mean(axis=0), X.T @ X / len(u) / len(u))
    got = inf._symmetry_statistic(u, L)
    assert got[0] == pytest.approx(expected[0], rel=1e-12, abs=1e-12)
    assert got[1] == expected[1]


def test_fit_data_retention_options():
    rng = np.random.default_rng(19)
    z = rng.standard_normal((400, 2))
    z[:, 1] = 0.5 * z[:, 0] + 0.8 * z[:, 1]
    u = av.to_pseudo_obs(z)
    b = av.Bicop.from_data(u)
    assert b._state.data is u  # already C-contiguous float64: no duplicate copy
    assert b.covariance().shape == (52, 52)
    b.drop_fit_data()
    assert b._state.data is None
    with pytest.raises(ValueError, match="data"):
        b.covariance()
    with pytest.raises(ValueError, match="data"):
        b.test_exchangeability()
    with pytest.raises(ValueError, match="data"):
        b.mi_lower_bound()
    assert b.fit_diagnostics().n == len(u)  # diagnostics still work without fit data

    b2 = av.Bicop.from_data(u, keep_data=False)
    assert b2._state is not None and b2._state.data is None
    assert b2.fit_diagnostics().n == len(u)
    b2.refine(max_iter=1)
    with pytest.raises(ValueError, match="data"):
        b2.standard_errors()


def test_wald_api(clayton_fit):
    u, b = clayton_fit
    V = b.covariance()
    assert V.shape == (52, 52) and np.allclose(V, V.T)
    assert np.linalg.eigvalsh(V)[0] > -1e-12
    se = b.standard_errors()
    assert np.all(se > 0)
    # a single coefficient: Wald = (theta / se)^2
    L = np.zeros((1, 52))
    p = int(np.flatnonzero((inf.grid().ij == 1) & (inf.grid().ik == 1))[0])
    L[0, p] = 1
    r = b.wald_test(L)
    assert r.df == 1 and r.statistic == pytest.approx((b.parameters[p] / se[p]) ** 2)
    assert r.pvalue == pytest.approx(stats.chi2.sf(r.statistic, 1))
    assert b.wald_test(L, r=[b.parameters[p]]).statistic == pytest.approx(0.0, abs=1e-20)
    with pytest.raises(ValueError):
        b.wald_test(np.zeros((1, 51)))
    with pytest.raises(ValueError):
        b.wald_test(L, r=[0.0, 1.0])
    with pytest.raises(ValueError):
        b.covariance(margins="bogus")


def test_symmetry_tests_power(clayton_fit):
    _, b = clayton_fit
    r = b.test_radial_symmetry(n_boot=39)  # Clayton: lower tail only
    assert r.pvalue == pytest.approx(1 / 40) and r.df == 6
    assert b.test_radial_symmetry(n_boot=0).pvalue < 1e-6
    ex = b.test_exchangeability(n_boot=39)  # Clayton is exchangeable
    assert ex.df == 4 and ex.pvalue > 0.025
    k = khoudraji(3000, 1)
    assert av.symmetry_test(k, "exchangeability", n_boot=39).pvalue == pytest.approx(1 / 40)
    assert av.symmetry_test(k, "exchangeability", n_boot=0).pvalue < 1e-6


def test_symmetry_test_api():
    u = gauss(300, 0.5, 2)
    r = av.symmetry_test(u, "radial", max_degree=8, n_boot=9, seed=1)
    assert r.df == 16 and 0.1 <= r.pvalue <= 1.0
    assert av.symmetry_test(u, "radial", max_degree=8, n_boot=9, seed=1) == r  # seeded
    assert av.symmetry_test(u, n_boot=0).df == 4
    for bad in (dict(symmetry="bogus"), dict(max_degree=2), dict(max_degree=9), dict(n_boot=-1)):
        with pytest.raises(ValueError):
            av.symmetry_test(u, **bad)
    with pytest.raises(ValueError):
        av.symmetry_test(u[:5])


def _null_rejections(gen, reps, n_boot, alpha=0.05):
    ex = ra = 0
    for s in range(reps):
        u = gen(s)
        ex += av.symmetry_test(u, "exchangeability", n_boot=n_boot, seed=s).pvalue < alpha
        ra += av.symmetry_test(u, "radial", n_boot=n_boot, seed=s).pvalue < alpha
    return ex / reps, ra / reps


def test_symmetry_tests_size_quick():
    ex, ra = _null_rejections(lambda s: x_shape(300, 0.8, 100 + s), 20, 19)
    assert ex <= 0.25 and ra <= 0.25


@pytest.mark.slow
@pytest.mark.parametrize("gen", ["gauss", "x_shape"])
def test_symmetry_tests_size_slow(gen):
    f = {"gauss": lambda s: gauss(500, 0.5, 1000 + s), "x_shape": lambda s: x_shape(500, 0.8, s)}
    ex, ra = _null_rejections(f[gen], 200, 99)
    assert ex <= 0.09 and ra <= 0.09


# ----------------------------------------------------------------------------- 5. score test


def test_chi2_sf_matches_scipy():
    for x, d in itertools.product((1e-3, 0.5, 3.0, 14.0, 28.0, 60.0, 400.0), (1, 2, 6, 14, 28, 52)):
        assert inf.chi2_sf(x, d) == pytest.approx(stats.chi2.sf(x, d), rel=1e-9, abs=1e-300)
    assert inf.chi2_sf(0.0, 3) == 1.0


def test_norm_ppf():
    for p in (1e-6, 0.025, 0.3, 0.5, 0.9, 0.975):
        assert inf.norm_ppf(p) == pytest.approx(stats.norm.ppf(p), abs=1e-12)


def test_permutation_moments_exact():
    """The centring and scaling are the exact permutation mean and covariance."""
    rng = np.random.default_rng(0)
    u = rng.random((6, 2))
    a, b, pairs = inf._hermite_cols(u)
    pairs = pairs[pairs.sum(1) <= 4]
    ja, kb = pairs[:, 0] - 1, pairs[:, 1] - 1
    T = np.array(
        [(a[:, ja] * b[list(pm)][:, kb]).mean(0) for pm in itertools.permutations(range(6))]
    )
    n = 6
    abar, bbar = a.mean(0), b.mean(0)
    sa = (a - abar).T @ (a - abar) / n
    sb = (b - bbar).T @ (b - bbar) / n
    np.testing.assert_allclose(T.mean(0), abar[ja] * bbar[kb], atol=1e-12)
    np.testing.assert_allclose(
        np.cov(T.T, bias=True), sa[np.ix_(ja, ja)] * sb[np.ix_(kb, kb)] / (n - 1), atol=1e-12
    )


def test_independence_test_api():
    u = gauss(500, 0.4, 1)
    r = av.independence_test(u)
    assert isinstance(r, av.IndependenceTest) and r.df == 6 and r.n == 500
    assert r.pvalue < 1e-8 and r.loglik_gain > 0
    assert av.independence_test(u, max_degree=8).df == 28
    rp = av.independence_test(u, max_degree=8, n_permutations=49, seed=1)
    assert rp.pvalue == pytest.approx(1 / 50)
    # invariant under monotone transforms of the margins only through ranks
    assert av.independence_test(av.to_pseudo_obs(u**3)).statistic == pytest.approx(r.statistic)
    for bad in (dict(max_degree=1), dict(max_degree=9), dict(n_permutations=-1)):
        with pytest.raises(ValueError):
            av.independence_test(u, **bad)
    with pytest.raises(ValueError):
        av.independence_test(u[:2])


def test_independence_test_degenerate_margin():
    u = np.column_stack([np.random.default_rng(0).random(50), np.full(50, 0.5)])
    r = av.independence_test(u)
    assert r.df == 0 and r.pvalue == 1.0


def _size(n, reps, seed, deg=4):
    rng = np.random.default_rng(seed)
    p = np.array(
        [
            av.independence_test(av.to_pseudo_obs(rng.random((n, 2))), max_degree=deg).pvalue
            for _ in range(reps)
        ]
    )
    return np.mean(p < 0.05)


def test_independence_test_size_quick():
    assert 0.02 <= _size(200, 600, 7) <= 0.085


@pytest.mark.slow
@pytest.mark.parametrize("n", [200, 1000, 10000])
def test_independence_test_size_slow(n):
    assert 0.035 <= _size(n, 2000 if n < 10000 else 600, n) <= 0.068


def test_independence_test_beats_kendall_on_x_shape():
    u = x_shape(300, 0.7, 11)
    assert av.independence_test(u).pvalue < 1e-4
    assert stats.kendalltau(u[:, 0], u[:, 1]).pvalue > 0.01


def test_one_step_gain_tracks_fit():
    """For weak dependence one Newton step from independence predicts the fitted gain."""
    u = gauss(5000, 0.1, 12)
    b = av.Bicop.from_data(u)
    st = b._state
    a0, _, _ = inf.model_moments(np.zeros(52))
    actual = st.n * (
        a0 - (b.log_normalizer - b.parameters @ st.mhat + np.sum(st.ridge * b.parameters**2))
    )
    assert av.independence_test(u).loglik_gain == pytest.approx(actual, rel=0.1)


# ----------------------------------------------------------------------------- 6. MI bound


def test_exact_log_partition_converged():
    t = av.Bicop.from_data(clayton(3000, 3.0, 4)).parameters
    assert abs(inf.exact_log_partition(t) - inf.exact_log_partition(t, nodes=320)) < 1e-9
    assert abs(inf.exact_log_partition(np.zeros(52))) < 1e-13


def test_mi_lower_bound_gaussian():
    rho = 0.6
    mi = -0.5 * math.log(1 - rho * rho)
    u = gauss(4000, rho, 13)
    b = av.Bicop.from_data(u)
    r = b.mi_lower_bound()
    assert r.method == "crossfit" and r.lower < r.estimate < r.upper
    assert r.lower <= mi and r.estimate <= mi + 2 * r.se
    assert r.estimate > 0.8 * mi  # and it is not trivially loose
    h = b.mi_lower_bound(gauss(4000, rho, 14))
    assert h.method == "holdout" and h.lower <= mi


def test_mi_lower_bound_independence_and_errors():
    u = av.to_pseudo_obs(np.random.default_rng(5).random((2000, 2)))
    b = av.Bicop.from_data(u)
    r = b.mi_lower_bound()
    assert r.lower <= 0.0 and r.estimate < 0.01
    with pytest.raises(ValueError):
        b.mi_lower_bound(level=1.0)
    with pytest.raises(ValueError):
        b.mi_lower_bound(folds=1)
    with pytest.raises(ValueError):
        av.Bicop.from_data(u[:5]).mi_lower_bound(folds=4)
