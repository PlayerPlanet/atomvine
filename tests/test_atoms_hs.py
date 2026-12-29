"""Tests of the experimental ATOMS-HS pair copula (atomvine.experimental.AtomsHSBicop)."""

import copy
import json
import math
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

import atomvine as av
from atomvine import _core

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from atomvine.experimental import AtomsHSBicop, ExperimentalWarning, FitControlsAtomsHS
    from atomvine.experimental._atoms_hs import CANDIDATES

pytestmark = pytest.mark.filterwarnings("ignore::atomvine.experimental.ExperimentalWarning")


def gaussian(n, seed, rho=0.7):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + math.sqrt(1.0 - rho * rho) * z[:, 1]
    return av.to_pseudo_obs(z)


def three_clusters(n, seed, sd=0.35):
    rng = np.random.default_rng(seed)
    mu = np.array([[-1.5, -1.5], [0.0, 1.5], [1.5, -0.5]])
    return av.to_pseudo_obs(mu[rng.integers(0, 3, n)] + sd * rng.standard_normal((n, 2)))


def grid_points(k=9):
    x = np.concatenate([[0.0, 1e-7, 0.002], np.linspace(0.03, 0.97, k), [0.998, 1 - 1e-7, 1.0]])
    return np.array([[a, b] for a in x for b in x])


@pytest.fixture(scope="module")
def gauss_fit():
    u = gaussian(2500, 11)
    b = AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=False, lam=3.0, power=4.0))
    return u, b


@pytest.fixture(scope="module")
def cluster_fit():
    u = three_clusters(1200, 11)
    b = AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=False, lam=1.0, power=3.0))
    return u, b


# ---- basis, configuration and warning ---------------------------------------------------------
def test_basis_parity_orthonormality_and_config():
    b = AtomsHSBicop()
    assert b.family == "atoms_hs"
    assert b.basis_config == {
        "M": 65,
        "Z": 4.5,
        "q": 8,
        "d_herm": 4,
        "n_knots": 17,
        "atoms": 8,
    }
    assert (b.M, b.Z, b.q, b.d_herm, b.r, b.n_knots, b.atoms) == (65, 4.5, 8, 4, 4, 17, 8)
    assert len(b.parameters) == 72 and b.npars == 72
    E = b.basis_E
    m = b.grid_m
    z = b.grid_z
    signs = b.reflection_signs
    rho = b.basis_rho
    assert E.shape == (8, 65)
    assert np.allclose(np.diff(z), z[1] - z[0], atol=1e-14)
    assert z[0] == -b.Z and z[-1] == b.Z and z[32] == 0.0
    assert np.allclose(m.sum(), 1.0, atol=1e-14)
    np.testing.assert_array_equal(m, m[::-1])
    assert set(np.unique(signs)) <= {-1.0, 1.0}
    # exact reflection parity e_i(-z) = sign_i e_i(z)
    np.testing.assert_allclose(E[:, ::-1], signs[:, None] * E, atol=1e-13)
    # orthonormal under the grid masses and zero mean
    np.testing.assert_allclose(E @ np.diag(m) @ E.T, np.eye(8), atol=1e-11)
    np.testing.assert_allclose(E @ m, 0.0, atol=1e-12)
    # deterministic sign convention: positive at the top node; roughness sorted ascending
    assert np.all(E[:, -1] > 0.0)
    assert np.all(np.diff(rho) >= 0.0)
    assert np.allclose(b.grid_u, ndtr(z), rtol=0, atol=1e-15)


def test_custom_basis_configurations():
    rng = np.random.default_rng(4)
    u = av.to_pseudo_obs(rng.standard_normal((500, 2)))
    cases = [
        (dict(M=61, Z=3.5), 72),
        (dict(q=10, d_herm=4), 108),
        (dict(q=4, d_herm=2, atoms=0), 16),
        (dict(q=4, d_herm=0), 24),
        (dict(atoms=16), 80),
        (dict(atoms=24), 88),
        (dict(atoms=False), 64),
    ]
    for kw, expected in cases:
        controls = FitControlsAtomsHS(auto=False, lam=3.0, power=4.0, **kw)
        b = AtomsHSBicop.from_data(u, controls)
        assert len(b.parameters) == expected
        assert b._c.npars == expected
        assert b.margin_error < 1e-9
        assert np.isfinite(b.logpdf(u)).all()
        E, m, signs = b.basis_E, b.grid_m, b.reflection_signs
        np.testing.assert_allclose(E @ np.diag(m) @ E.T, np.eye(b.q), atol=1e-10)
        np.testing.assert_allclose(E[:, ::-1], signs[:, None] * E, atol=1e-12)
        d = json.loads(json.dumps(b.to_dict()))
        c = AtomsHSBicop.from_dict(d)
        assert c.basis_config == b.basis_config
        np.testing.assert_array_equal(c.pdf(u[:20]), b.pdf(u[:20]))


def test_core_counts_fit_matches_fit():
    # rank=False on pseudo-observations already quantile-grid-aligned, vs explicit counts
    rng = np.random.default_rng(2)
    u = av.to_pseudo_obs(rng.standard_normal((120, 2)))
    s = _core.AtomsHSFitSettings()
    s.automatic = False
    s.lam = 2.0
    s.power = 3.0
    b = _core.AtomsHSCopula.fit(u, s)
    # build the same quarter-binned counts from the grid locate rule
    cfg = b.config
    M = cfg.M
    zc = np.asarray(b.grid_z)
    uc = np.asarray(b.grid_u)
    ut = np.concatenate([[0.0], uc, [1.0]])
    w = np.diff(ut)

    def quarters(x):
        x = np.clip(x, 0.0, 1.0)
        i = np.clip(np.searchsorted(ut, x, side="right") - 1, 0, M)
        sf = (x - ut[i]) / w[i]
        j = np.rint(4 * sf).astype(int)
        idx = np.stack([np.clip(i - 1, 0, M - 1), np.clip(i, 0, M - 1)], axis=1)
        return idx, np.stack([4 - j, j], axis=1)

    ia, wa = quarters(u[:, 0])
    ib, wb = quarters(u[:, 1])
    flat = (ia[:, :, None] * M + ib[:, None, :]).ravel()
    wt = (wa[:, :, None] * wb[:, None, :]).ravel()
    N = np.bincount(flat, weights=wt, minlength=M * M).astype(np.int64)
    b2 = _core.AtomsHSCopula.fit_counts(N, s)
    np.testing.assert_allclose(b.parameters, b2.parameters, rtol=0, atol=1e-12)
    assert b.edf == pytest.approx(b2.edf, abs=1e-10)


# ---- independence, margins and copula properties ----------------------------------------------
def test_independence_copula():
    b = AtomsHSBicop()
    x = grid_points(11)
    np.testing.assert_allclose(b.pdf(x), 1.0, atol=1e-12)
    np.testing.assert_allclose(b.logpdf(x), 0.0, atol=1e-12)
    np.testing.assert_allclose(b.cdf(x), x[:, 0] * x[:, 1], atol=1e-12)
    np.testing.assert_allclose(b.hfunc1(x), x[:, 1], atol=1e-12)
    np.testing.assert_allclose(b.hfunc2(x), x[:, 0], atol=1e-12)
    p = np.linspace(0, 1, 51)
    u = np.linspace(0, 1, 51)
    np.testing.assert_allclose(b.hinv1(np.column_stack([u, p])), p, atol=1e-12)
    np.testing.assert_allclose(b.hinv2(np.column_stack([p, u])), p, atol=1e-12)
    lp, h1, h2 = b.eval_batch(x)
    np.testing.assert_allclose(lp, 0.0, atol=1e-12)
    np.testing.assert_allclose(h1, x[:, 1], atol=1e-12)
    np.testing.assert_allclose(h2, x[:, 0], atol=1e-12)
    assert b.is_independence and not b._c.fitted
    assert b.penalty is None and math.isnan(b.edf) and b.nobs == 0
    assert b.margin_error < 1e-12
    assert "not fitted" in repr(b)
    # parameters built zero also give exact independence
    c = AtomsHSBicop(parameters=np.zeros(72))
    assert c.is_independence
    np.testing.assert_allclose(c.pdf(x), 1.0, atol=1e-12)


@pytest.mark.parametrize("which", ["gauss_fit", "cluster_fit"])
def test_margins_uniform(which, request):
    _, b = request.getfixturevalue(which)
    assert b.margin_error < 1e-10
    x = np.linspace(0, 1, 41)
    ones = np.ones_like(x)
    np.testing.assert_allclose(b.cdf(np.column_stack([x, ones])), x, atol=1e-10)
    np.testing.assert_allclose(b.cdf(np.column_stack([ones, x])), x, atol=1e-10)
    np.testing.assert_allclose(b.hfunc1(np.column_stack([x, ones])), 1.0, atol=1e-10)
    np.testing.assert_allclose(b.hfunc2(np.column_stack([ones, x])), 1.0, atol=1e-10)
    np.testing.assert_allclose(b.hfunc1(np.column_stack([x, 0 * x])), 0.0, atol=1e-12)
    np.testing.assert_allclose(b.hfunc2(np.column_stack([0 * x, x])), 0.0, atol=1e-12)
    t = (np.arange(20000) + 0.5) / 20000
    for a in (0.01, 0.4, 0.93):
        col = np.column_stack([np.full_like(t, a), t])
        assert b.pdf(col).mean() == pytest.approx(1.0, abs=2e-4)
        row = np.column_stack([t, np.full_like(t, a)])
        assert b.pdf(row).mean() == pytest.approx(1.0, abs=2e-4)


@pytest.mark.parametrize("which", ["gauss_fit", "cluster_fit"])
def test_h_cdf_hinv_against_quadrature(which, request):
    _, b = request.getfixturevalue(which)
    points = [(0.3, 0.6), (0.95, 0.2), (0.01, 0.99), (0.5, 0.5), (0.999, 0.001)]
    pts = b.grid_u
    for a, c in points:
        for hfun, axis in ((b.hfunc1, 1), (b.hfunc2, 0)):
            if axis == 1:
                den, _ = quad(
                    lambda y: b.pdf(np.array([[a, y]]))[0],
                    0.0,
                    1.0,
                    points=pts,
                    limit=300,
                    epsabs=1e-10,
                    epsrel=1e-10,
                )
                num, _ = quad(
                    lambda y: b.pdf(np.array([[a, y]]))[0],
                    0.0,
                    c,
                    points=pts,
                    limit=300,
                    epsabs=1e-10,
                    epsrel=1e-10,
                )
                val = hfun(np.array([[a, c]]))[0]
            else:
                den, _ = quad(
                    lambda x: b.pdf(np.array([[x, c]]))[0],
                    0.0,
                    1.0,
                    points=pts,
                    limit=300,
                    epsabs=1e-10,
                    epsrel=1e-10,
                )
                num, _ = quad(
                    lambda x: b.pdf(np.array([[x, c]]))[0],
                    0.0,
                    a,
                    points=pts,
                    limit=300,
                    epsabs=1e-10,
                    epsrel=1e-10,
                )
                val = hfun(np.array([[a, c]]))[0]
            assert val == pytest.approx(num / den, abs=1e-8)
        cdf_val = b.cdf(np.array([[a, c]]))[0]
        qcdf, _ = quad(
            lambda x: b.hfunc1(np.array([[x, c]]))[0],
            0.0,
            a,
            points=pts,
            limit=300,
            epsabs=1e-10,
            epsrel=1e-10,
        )
        assert cdf_val == pytest.approx(qcdf, abs=1e-8)
    # batch evaluation shares one locate and agrees with the point methods
    x = np.vstack([grid_points(7), np.random.default_rng(3).random((200, 2))])
    lp, h1, h2 = b.eval_batch(x)
    np.testing.assert_allclose(lp, b.logpdf(x), atol=1e-13)
    np.testing.assert_allclose(h1, b.hfunc1(x), atol=1e-13)
    np.testing.assert_allclose(h2, b.hfunc2(x), atol=1e-13)


@pytest.mark.parametrize("which", ["gauss_fit", "cluster_fit"])
def test_hinv_round_trip_and_boundaries(which, request):
    _, b = request.getfixturevalue(which)
    rng = np.random.default_rng(0)
    w = np.vstack([rng.random((2000, 2)), grid_points(7)])
    w = np.clip(w, 0.0, 1.0)
    v = b.hinv1(w)
    np.testing.assert_allclose(b.hfunc1(np.column_stack([w[:, 0], v])), w[:, 1], atol=1e-10)
    u = b.hinv2(w)
    np.testing.assert_allclose(b.hfunc2(np.column_stack([u, w[:, 1]])), w[:, 0], atol=1e-10)
    assert np.all((v >= 0) & (v <= 1) & (u >= 0) & (u <= 1))
    p = np.linspace(0.0, 1.0, 101)
    for cond in (0.01, 0.4, 0.93):
        vals = b.hinv1(np.column_stack([np.full_like(p, cond), p]))
        assert np.all(np.diff(vals) >= -1e-13)
        np.testing.assert_allclose(b.hfunc1(np.column_stack([np.full_like(p, cond), vals])), p, atol=1e-9)
        vals2 = b.hinv2(np.column_stack([p, np.full_like(p, cond)]))
        assert np.all(np.diff(vals2) >= -1e-13)
        np.testing.assert_allclose(b.hfunc2(np.column_stack([vals2, np.full_like(p, cond)])), p, atol=1e-9)
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.0], [1.0, 0.5]])
    for fn in ("pdf", "logpdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2"):
        assert np.all(np.isfinite(getattr(b, fn)(x))), fn
        assert getattr(b, fn)(np.zeros((0, 2))).shape == (0,)


# ---- fit convergence, diagnostics and accuracy/EDF sanity -------------------------------------
def test_fit_convergence_certificate(cluster_fit):
    u, b = cluster_fit
    diag = b.fit_diagnostics()
    assert diag["converged"] is True
    assert diag["grad_inf"] < 1e-6
    assert diag["margin_error"] < 1e-9
    assert b.grad_inf == pytest.approx(diag["grad_inf"])
    assert b.penalty == (1.0, 3.0)
    assert b.nobs == len(u) and b.fit_iterations == diag["iterations"] > 0
    assert b.sinkhorn_sweeps == diag["sinkhorn_sweeps"] > 0
    assert 0.0 < b.edf < 72.0
    assert b.npars == b.edf
    assert np.isfinite(b.objective) and np.isfinite(b.fit_loglik)
    assert b.fit_loglik == pytest.approx(b._info["loglik"], abs=0)
    assert b.theta.shape == (8, 8) and b.gamma.shape == (8,)
    assert np.all(np.isfinite(b.parameters))
    # aic/bic use the effective degrees of freedom as npars
    x = u[:200]
    ll = b.loglik(x)
    assert b.aic(x) == pytest.approx(-2.0 * ll + 2.0 * b.edf)
    assert b.bic(x) == pytest.approx(-2.0 * ll + math.log(len(x)) * b.edf)
    # unfitted/constructed copulas carry no fit certificate
    with pytest.raises(ValueError, match="fit_diagnostics"):
        AtomsHSBicop(parameters=b.parameters, basis=b.basis_config).fit_diagnostics()


def test_penalty_reduces_edf(cluster_fit):
    u, _ = cluster_fit
    weak = AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=False, lam=0.1, power=3.0))
    strong = AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=False, lam=30.0, power=3.0))
    assert strong.edf < weak.edf
    assert np.linalg.norm(strong.parameters) < np.linalg.norm(weak.parameters)
    assert strong.grad_inf < 1e-6 and weak.grad_inf < 1e-6


def test_auto_aic_path_matches_fixed_winner():
    u = three_clusters(700, 5)
    b = AtomsHSBicop.from_data(u)
    assert b.penalty in CANDIDATES
    lam, power = b.penalty
    fixed = AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=False, lam=lam, power=power))
    # auto invokes the exact fixed-penalty path for every candidate
    np.testing.assert_allclose(b.parameters, fixed.parameters, rtol=0, atol=1e-11)
    assert b.edf == pytest.approx(fixed.edf, abs=1e-8)
    assert 0.0 < b.edf <= 72.0


def test_gaussian_accuracy_and_edf(gauss_fit):
    _, b = gauss_fit
    rho = 0.7
    v = gaussian(20000, 123)
    # true Gaussian copula mean log-density = -log(1 - rho^2) / 2 = 0.3367
    assert b.logpdf(v).mean() == pytest.approx(-0.5 * math.log(1.0 - rho * rho), abs=0.08)
    assert 3.0 < b.edf < 30.0
    assert b.logpdf(v).min() > -10.0


def test_odd_shape_accuracy_sanity():
    from benchmarks.odd_shapes import SHAPE_SETS

    shape = SHAPE_SETS["core"][0]  # x-shape
    u, _ = shape.sample(1000, 7)
    ut, lt = shape.sample(5000, 10_007)
    up = av.to_pseudo_obs(u)
    b = AtomsHSBicop.from_data(up, FitControlsAtomsHS(auto=False, lam=1.0, power=3.0))
    kl = float(np.mean(lt - b.logpdf(ut)))
    assert np.isfinite(kl) and 0.0 < kl < 0.15
    assert 2.0 < b.edf < 40.0
    assert b.fit_diagnostics()["converged"]


def test_independent_data_fit_low_complexity():
    rng = np.random.default_rng(8)
    u = av.to_pseudo_obs(rng.random((800, 2)))
    b = AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=False, lam=3.0, power=4.0))
    assert b.fit_diagnostics()["converged"]
    assert b.edf < 25.0
    assert abs(b.logpdf(u).mean()) < 0.15
    # exact uniform-margin (Latin-hypercube-like) edge case also fits cleanly
    perm = np.random.default_rng(9).permutation(600)
    latin = np.column_stack([(np.arange(600) + 1) / 601.0, (perm + 1) / 601.0])
    c = AtomsHSBicop.from_data(latin, FitControlsAtomsHS(auto=False, lam=3.0, power=4.0))
    assert c.margin_error < 1e-9 and np.isfinite(c.logpdf(latin)).all()


# ---- symmetry, reflection and swap ------------------------------------------------------------
def test_exact_symmetry_transforms():
    phi = np.random.default_rng(12).standard_normal(72) * 0.12
    b = AtomsHSBicop(parameters=phi)
    x = np.random.default_rng(1).random((500, 2))
    signs = b.reflection_signs
    q = b.q
    th = phi[: q * q].reshape(q, q)
    br1 = b.reflected("u1")
    np.testing.assert_allclose(br1.theta, signs[:, None] * th, atol=1e-12)
    np.testing.assert_allclose(br1.gamma, b.gamma[[3, 2, 1, 0, 7, 6, 5, 4]], atol=1e-12)
    np.testing.assert_allclose(
        br1.pdf(x), b.pdf(np.column_stack([1.0 - x[:, 0], x[:, 1]])), atol=1e-11
    )
    br2 = b.reflected("u2")
    np.testing.assert_allclose(br2.theta, th * signs[None, :], atol=1e-12)
    np.testing.assert_allclose(br2.gamma, b.gamma[[2, 3, 0, 1, 6, 7, 4, 5]], atol=1e-12)
    np.testing.assert_allclose(
        br2.pdf(x), b.pdf(np.column_stack([x[:, 0], 1.0 - x[:, 1]])), atol=1e-11
    )
    bt = b.transposed()
    np.testing.assert_allclose(bt.theta, th.T, atol=1e-12)
    for j in range(2):
        # swap maps atom corners (0,1) <-> (2,3) for each Clayton/Gumbel block
        perm = [0, 1, 3, 2] if j == 0 else [4, 5, 7, 6]
        np.testing.assert_allclose(bt.gamma[j * 4 : (j + 1) * 4], b.gamma[perm], atol=1e-12)
    np.testing.assert_allclose(bt.pdf(x), b.pdf(x[:, ::-1]), atol=1e-11)
    # D4 conventions of rotated()
    for deg, hfun in (
        (0, lambda z: z),
        (90, lambda z: np.column_stack([z[:, 1], 1.0 - z[:, 0]])),
        (180, lambda z: 1.0 - z),
        (270, lambda z: np.column_stack([1.0 - z[:, 1], z[:, 0]])),
    ):
        bd = b.rotated(deg)
        np.testing.assert_allclose(bd.logpdf(x), b.logpdf(hfun(x)), atol=1e-10)
        np.testing.assert_allclose(bd.pdf(x), b.pdf(hfun(x)), rtol=1e-9, atol=1e-12)
        # transformed copula is a valid copula with uniform margins
        xm = np.linspace(0.0, 1.0, 11)
        np.testing.assert_allclose(bd.cdf(np.column_stack([xm, np.ones_like(xm)])), xm, atol=1e-9)
    # involutions and composition
    np.testing.assert_allclose(br1.reflected("u1").parameters, b.parameters, atol=1e-12)
    np.testing.assert_allclose(bt.transposed().parameters, b.parameters, atol=1e-12)
    np.testing.assert_allclose(
        b.rotated(90).rotated(90).parameters, b.rotated(180).parameters, atol=1e-12
    )
    with pytest.raises(ValueError, match="degrees"):
        b.rotated(45)
    with pytest.raises(ValueError, match="axis"):
        b.reflected("u3")


def test_fit_equivariance_under_d4():
    u = three_clusters(900, 4)
    x = np.random.default_rng(7).random((1000, 2))
    controls = FitControlsAtomsHS(auto=False, lam=1.0, power=3.0)
    b = AtomsHSBicop.from_data(u, controls)
    ur1 = np.column_stack([1.0 - u[:, 0], u[:, 1]])
    br = AtomsHSBicop.from_data(ur1, controls)
    np.testing.assert_allclose(
        br.logpdf(x), b.logpdf(np.column_stack([1.0 - x[:, 0], x[:, 1]])), atol=1e-4
    )
    ut = u[:, ::-1]
    bt = AtomsHSBicop.from_data(ut, controls)
    np.testing.assert_allclose(bt.logpdf(x), b.logpdf(x[:, ::-1]), atol=1e-4)
    # transformed fitted copula matches its parameters and carries the fit summary
    bref = b.reflected("u1")
    np.testing.assert_allclose(bref.logpdf(x), b.logpdf(np.column_stack([1 - x[:, 0], x[:, 1]])), atol=1e-10)
    assert bref.edf == b.edf and bref.penalty == b.penalty


# ---- serialization, parameters and copy semantics ---------------------------------------------
def test_to_dict_from_dict_round_trip(cluster_fit):
    _, b = cluster_fit
    d = json.loads(json.dumps(b.to_dict()))
    c = AtomsHSBicop.from_dict(d)
    x = grid_points()
    np.testing.assert_array_equal(c.pdf(x), b.pdf(x))  # bit for bit via stored scaling
    np.testing.assert_array_equal(c.hinv1(x), b.hinv1(x))
    assert c.basis_config == b.basis_config
    assert c.penalty == b.penalty and c.edf == b.edf and c.nobs == b.nobs
    assert repr(c) == repr(b)
    # without scaling vectors the margins are solved again
    d2 = dict(d, scaling=None)
    np.testing.assert_allclose(AtomsHSBicop.from_dict(d2).pdf(x), b.pdf(x), rtol=1e-8)
    # tampered scaling falls back to Sinkhorn
    d3 = dict(d, scaling=[[1.0] * 65, [1.0] * 65])
    np.testing.assert_allclose(AtomsHSBicop.from_dict(d3).pdf(x), b.pdf(x), rtol=1e-8)
    with pytest.raises(ValueError, match="family"):
        AtomsHSBicop.from_dict(dict(d, family="sink4"))
    with pytest.raises(ValueError, match="parameters"):
        AtomsHSBicop.from_dict({k: v for k, v in d.items() if k != "parameters"})
    for bad_sc in ([[1.0] * 65], [[1.0] * 65, [1.0] * 64], [[float("nan")] * 65, [1.0] * 65]):
        with pytest.raises(ValueError):
            AtomsHSBicop.from_dict(dict(d, scaling=bad_sc))
    with pytest.raises(ValueError):
        AtomsHSBicop.from_dict(dict(d, fit=[]))
    with pytest.raises(ValueError):
        AtomsHSBicop.from_dict(dict(d, basis="oops"))
    with pytest.raises(ValueError):
        AtomsHSBicop.from_dict(dict(d, basis=dict(d["basis"], r=99)))
    with pytest.raises(ValueError):
        AtomsHSBicop.from_dict(dict(d, basis=dict(d["basis"], q=0)))
    with pytest.raises(ValueError):
        AtomsHSBicop.from_dict(dict(d, parameters=[0.0] * 10))


def test_parameters_constructor_and_copy_semantics():
    x = grid_points()
    phi = np.zeros(72)
    phi[1] = 0.4
    phi[-1] = 0.2
    b = AtomsHSBicop(parameters=phi)
    np.testing.assert_array_equal(b.parameters, phi)
    assert b.theta.shape == (8, 8) and b.gamma.shape == (8,)
    assert b.margin_error < 1e-9
    assert {k: b.basis_config[k] for k in ("M", "Z", "q", "d_herm", "n_knots", "atoms")} == {
        "M": 65,
        "Z": 4.5,
        "q": 8,
        "d_herm": 4,
        "n_knots": 17,
        "atoms": 8,
    }
    c = AtomsHSBicop(parameters=phi, basis=dict(b.basis_config, r=4))
    np.testing.assert_array_equal(c.pdf(x), b.pdf(x))
    c2 = copy.copy(b)
    assert c2._c is b._c
    np.testing.assert_array_equal(c2.pdf(x), b.pdf(x))
    with pytest.raises(ValueError, match="72"):
        AtomsHSBicop(parameters=np.zeros(71))
    with pytest.raises(ValueError, match="finite"):
        AtomsHSBicop(parameters=np.full(72, np.nan))
    with pytest.raises(ValueError):
        AtomsHSBicop(parameters=phi, basis={"q": 4, "d_herm": 2, "atoms": 0})


# ---- input contract and edge cases -------------------------------------------------------------
BAD = [np.nan, np.inf, -np.inf, -0.5, 1.5]


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("col", [0, 1])
def test_fit_rejects_bad_input(bad, col):
    u = gaussian(200, 1)
    u[17, col] = bad
    with pytest.raises(ValueError):
        AtomsHSBicop.from_data(u)
    with pytest.raises(ValueError):
        _core.AtomsHSCopula.fit(u, FitControlsAtomsHS()._to_core())


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("fn", ["pdf", "logpdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2"])
def test_evaluators_reject_bad_input(gauss_fit, fn, bad):
    _, b = gauss_fit
    x = np.array([[0.2, 0.3], [0.5, 0.5]])
    x[1, 1] = bad
    with pytest.raises(ValueError):
        getattr(b, fn)(x)
    with pytest.raises(ValueError):
        getattr(b._c, fn)(x)


def test_boundary_and_malformed_inputs(gauss_fit):
    _, b = gauss_fit
    u = gaussian(300, 2)
    u[:5] = [[0, 0], [1, 1], [0, 1], [1, 0], [0.5, 1]]
    edge = AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=False, lam=3.0, power=4.0))
    assert np.isfinite(edge.logpdf(u)).all()
    with pytest.raises(ValueError, match="at least 2"):
        AtomsHSBicop.from_data(np.zeros((0, 2)))
    with pytest.raises(ValueError, match="at least 2"):
        AtomsHSBicop.from_data(np.array([[0.3, 0.4]]))
    with pytest.raises(ValueError, match="columns"):
        AtomsHSBicop.from_data(np.random.default_rng(0).random((10, 3)))
    with pytest.raises(ValueError):
        AtomsHSBicop.from_data(np.random.default_rng(0).random(10))
    with pytest.raises(ValueError):
        b.simulate(-1)
    assert b.simulate(0).shape == (0, 2)
    assert b.pdf(np.zeros((0, 2))).shape == (0,)
    assert b.aic(np.array([[0.2, 0.3], [0.5, 0.5]])) == pytest.approx(
        -2.0 * b.loglik(np.array([[0.2, 0.3], [0.5, 0.5]])) + 2.0 * b.edf
    )


def test_simulate_reproducible(cluster_fit):
    _, b = cluster_fit
    s1 = b.simulate(4000, seeds=[1, 2])
    s2 = b.simulate(4000, seeds=[1, 2])
    s3 = b.sample(4000, seeds=[3])
    np.testing.assert_array_equal(s1, s2)
    assert not np.array_equal(s1, s3)
    assert s1.shape == (4000, 2) and np.all((s1 >= 0) & (s1 <= 1))
    for j in range(2):
        x = np.sort(s1[:, j])
        ks = np.max(np.abs(x - (np.arange(1, 4001) - 0.5) / 4000))
        assert ks < 1.63 / math.sqrt(4000)
    u, _ = cluster_fit
    assert b.logpdf(s1).mean() == pytest.approx(b.logpdf(u).mean(), abs=0.15)


def test_controls_validation():
    with pytest.raises(ValueError, match="auto=False"):
        FitControlsAtomsHS(lam=1.0)._to_core()
    with pytest.raises(ValueError, match="non-negative"):
        FitControlsAtomsHS(auto=False, lam=-1.0)._to_core()
    with pytest.raises(ValueError, match="non-negative"):
        FitControlsAtomsHS(auto=False, power=float("nan"))._to_core()
    with pytest.raises(ValueError, match="num_threads"):
        FitControlsAtomsHS(num_threads=-1)._to_core()
    for bad in (
        dict(M=4),
        dict(Z=0.0),
        dict(Z=float("nan")),
        dict(q=0),
        dict(d_herm=-1),
        dict(d_herm=9),
        dict(n_knots=3),
        dict(atoms=7),
        dict(q=65),
        dict(q=20, d_herm=0, n_knots=4),
    ):
        with pytest.raises(ValueError):
            FitControlsAtomsHS(auto=False, **bad)._to_core()
    c = FitControlsAtomsHS(auto=False, lam=3.0, power=4.0, atoms=False)
    assert c.atom_count == 0 and c.r == 4 and c.zmax == 4.5
    assert c._basis_dict()["atoms"] == 0
    # r is configurable explicitly but must equal q - d_herm
    c2 = FitControlsAtomsHS(auto=False, q=10, r=6)
    assert c2.r == 6 and c2._basis_dict() == {
        "M": 65,
        "Z": 4.5,
        "q": 10,
        "d_herm": 4,
        "n_knots": 17,
        "atoms": 8,
    }
    with pytest.raises(ValueError, match="q - d_herm"):
        FitControlsAtomsHS(auto=False, q=10, r=7)
    b2 = AtomsHSBicop.from_data(gaussian(300, 3), c2)
    assert len(b2.parameters) == 108 and b2.r == 6 and b2.zmax == 4.5 and b2.atom_count == 8


def test_threads_and_kernels_deterministic():
    u = three_clusters(800, 8)
    base = FitControlsAtomsHS(auto=False, lam=1.0, power=3.0, num_threads=1)
    one = AtomsHSBicop.from_data(u, base)
    many = AtomsHSBicop.from_data(
        u, FitControlsAtomsHS(auto=False, lam=1.0, power=3.0, num_threads=0)
    )
    four = AtomsHSBicop.from_data(
        u, FitControlsAtomsHS(auto=False, lam=1.0, power=3.0, num_threads=4)
    )
    np.testing.assert_array_equal(one.parameters, many.parameters)
    np.testing.assert_array_equal(one.parameters, four.parameters)
    start = av.kernel_name()
    try:
        assert _core.set_kernels("generic")
        g = AtomsHSBicop.from_data(u, base)
        if not _core.set_kernels("avx2"):
            pytest.skip("no AVX2 on this CPU")
        a = AtomsHSBicop.from_data(u, base)
    finally:
        _core.set_kernels(start)
    np.testing.assert_allclose(a.parameters, g.parameters, atol=1e-7, rtol=1e-7)
    x = grid_points()
    np.testing.assert_allclose(a.logpdf(x), g.logpdf(x), atol=1e-7)
    assert a.margin_error < 1e-9 and g.margin_error < 1e-9
    assert issubclass(ExperimentalWarning, FutureWarning)
