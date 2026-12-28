"""h-functions: tables against the exact path, the exact path against scipy, and gradients.

h-functions are normalised conditional CDFs, h(v | u) = int_0^v c(u, t) dt / int_0^1 c(u, t) dt.
"""

import numpy as np
import pytest
from scipy import integrate, stats

import atomvine as av

ULO = stats.norm.cdf(-3.5)
EDGE = [1e-6, 1e-4, ULO, 1e-3, 5e-3, 0.02, 0.1, 0.5]
EDGE = np.array(EDGE + [1 - x for x in EDGE[::-1][1:]])


def corner_points(seed=0):
    uu, vv = np.meshgrid(EDGE, EDGE, indexing="ij")
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(
        np.vstack([np.column_stack([uu.ravel(), vv.ravel()]), rng.random((100, 2))])
    )


def t3(n=20_000, rho=0.7, seed=0):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky([[1, rho], [rho, 1]])
    x = (rng.standard_normal((n, 2)) @ L.T) / np.sqrt(rng.chisquare(3, (n, 1)) / 3)
    return stats.t.cdf(x, 3)


def clayton(n, th, seed):
    rng = np.random.default_rng(seed)
    u1, w = rng.random(n), rng.random(n)
    u2 = (u1 ** (-th) * (w ** (-th / (1 + th)) - 1) + 1) ** (-1 / th)
    return np.column_stack([u1, u2])


def gumbel(n, th, seed):
    # Marshall-Olkin with a positive stable frailty (Kanter's representation).
    rng = np.random.default_rng(seed)
    a = 1.0 / th
    U, W = rng.uniform(0, np.pi, n), rng.exponential(size=n)
    S = (np.sin(a * U) / np.sin(U) ** (1 / a)) * (np.sin((1 - a) * U) / W) ** ((1 - a) / a)
    E = rng.exponential(size=(n, 2))
    return np.exp(-((E / S[:, None]) ** a))


def frank(n, th, seed):
    rng = np.random.default_rng(seed)
    u1, w = rng.random(n), rng.random(n)
    u2 = -np.log1p(w * np.expm1(-th) / (w + (1 - w) * np.exp(-th * u1))) / th
    return np.column_stack([u1, u2])


def gaussian(n, rho, seed):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    return stats.norm.cdf(z)


def random_theta(seed):
    rng = np.random.default_rng(seed)
    deg = np.array([j + k for j in range(9) for k in range(9) if 0 < j + k <= 8])
    th = np.concatenate([rng.normal(0, 0.4, 44) / deg, rng.normal(0, 0.5, 8)])
    return av.Bicop(th)


SAMPLES = {
    "t3": lambda: t3(),
    "clayton": lambda: clayton(20_000, 3.0, 1),
    "clayton-90": lambda: clayton(20_000, 3.0, 2)[:, ::-1] * [1, -1] + [0, 1],
    "gumbel": lambda: gumbel(20_000, 2.5, 3),
    "gumbel-180": lambda: 1 - gumbel(20_000, 2.5, 4),
    "frank": lambda: frank(20_000, 8.0, 5),
    "gaussian": lambda: gaussian(20_000, -0.8, 6),
}


@pytest.fixture(scope="module", params=[*SAMPLES, "random", "independence"])
def cop(request):
    if request.param == "random":
        return random_theta(11)
    if request.param == "independence":
        return av.Bicop()
    return av.Bicop.from_data(av.to_pseudo_obs(SAMPLES[request.param]()))


@pytest.fixture(scope="module")
def t3cop():
    return av.Bicop.from_data(av.to_pseudo_obs(t3()))


def scipy_h(b, u, v, which=1):
    """Normalised conditional CDF by adaptive quadrature in the running normal score."""

    def g(s):
        r = stats.norm.cdf(s)
        x = np.array([[u, r]]) if which == 1 else np.array([[r, v]])
        return float(b.pdf(x)[0]) * stats.norm.pdf(s)

    run = v if which == 1 else u
    x = stats.norm.ppf(run)
    kw = dict(limit=400, epsabs=1e-13, epsrel=1e-12)
    pieces = [(-40.0, -3.5), (-3.5, 3.5), (3.5, 40.0)]
    den = sum(integrate.quad(g, a, c, **kw)[0] for a, c in pieces)
    num = sum(integrate.quad(g, a, min(c, x), **kw)[0] for a, c in pieces if x > a)
    return num / den


def test_exact_matches_scipy(t3cop):
    pts = [(0.001, 0.001), (0.999, 0.999), (0.001, 0.3), (0.5, 0.3), (0.02, 0.995), (1e-6, 0.4)]
    for which in (1, 2):
        f = t3cop.hfunc1 if which == 1 else t3cop.hfunc2
        ex = f(np.array(pts), method="exact")
        sp = np.array([scipy_h(t3cop, u, v, which) for u, v in pts])
        np.testing.assert_allclose(ex, sp, atol=1e-10, rtol=0)


def test_rows_are_not_exactly_normalised(t3cop):
    # The reason h is normalised by the row integral: with A(theta) from a finite quadrature,
    # int_0^1 c(u, t) dt differs from 1 near the corners.
    s = np.linspace(-8, 8, 4001)
    g = t3cop.pdf(np.column_stack([np.full_like(s, 0.001), stats.norm.cdf(s)])) * stats.norm.pdf(s)
    assert abs(integrate.trapezoid(g, s) - 1.0) > 1e-3


def test_table_vs_exact(cop):
    P = corner_points()
    for f in (cop.hfunc1, cop.hfunc2):
        err = np.abs(f(P) - f(P, method="exact"))
        assert err.max() < 2e-6, (err.max(), P[np.argmax(err)])


def test_tail_closed_form(t3cop):
    # Beyond the clip the conditional density is constant in the running uniform.
    u = np.full(3, 0.3)
    v = np.array([1e-9, 1e-6, ULO])
    h = t3cop.hfunc1(np.column_stack([u, v]), method="exact")
    np.testing.assert_allclose(h / v, h[-1] / v[-1], rtol=1e-9)
    # ... and for a conditioning value beyond the clip it equals that at the clip.
    a = t3cop.hfunc1(np.array([[1e-9, 0.3], [ULO, 0.3]]), method="exact")
    assert a[0] == pytest.approx(a[1], abs=1e-12)


def test_hinv_roundtrip(cop):
    P = corner_points(1)
    for h, hinv, swap in ((cop.hfunc1, cop.hinv1, False), (cop.hfunc2, cop.hinv2, True)):
        p = h(P)
        X = np.column_stack([p, P[:, 1]]) if swap else np.column_stack([P[:, 0], p])
        back = hinv(X)
        target = P[:, 0] if swap else P[:, 1]
        # Compare in normal scores (the h-functions are flat beyond the clip in score space,
        # and outputs are clamped to [1e-10, 1 - 1e-10]). Where the conditional density in the
        # score, c * phi(z), is tiny the inverse is ill-conditioned: weight the error by it.
        ok = (p > 1e-9) & (p < 1 - 1e-9)
        zb, zt = stats.norm.ppf(back[ok]), stats.norm.ppf(target[ok])
        dens = cop.pdf(P[ok]) * stats.norm.pdf(np.clip(zt, -3.5, 3.5))
        assert np.all(np.abs(zb - zt) * np.minimum(dens, 1.0) <= 1e-11 + 1e-7 * dens)
        Y = np.column_stack([back, P[:, 1]]) if swap else np.column_stack([P[:, 0], back])
        np.testing.assert_allclose(h(Y), p, atol=1e-12)


def test_cdf(t3cop):
    x = np.array([1e-4, 0.01, 0.3, 0.7, 0.999])
    np.testing.assert_allclose(t3cop.cdf(np.column_stack([x, np.ones_like(x)])), x, atol=1e-12)
    for u, v in [(0.3, 0.6), (0.01, 0.02), (0.98, 0.995)]:
        ref = integrate.quad(
            lambda r, v=v: float(t3cop.hfunc1(np.array([[r, v]]), method="exact")[0]),
            0,
            u,
            limit=200,
            epsabs=1e-12,
        )[0]
        assert float(t3cop.cdf(np.array([[u, v]]))[0]) == pytest.approx(ref, abs=1e-6)


def test_log_normalizer_default(t3cop):
    b = av.Bicop(t3cop.parameters)
    # Fits compute A(theta) with float32 kernels; log_partition uses float64.
    assert b.log_normalizer == pytest.approx(t3cop.log_normalizer, abs=1e-7)
    assert av.Bicop(np.zeros(52)).is_independence


# ---- gradients against finite differences ----------------------------------------------

GRAD_PTS = np.array([[0.3, 0.6], [0.02, 0.05], [0.97, 0.4], [0.5, 0.001], [1e-5, 0.7]])


def _fd_theta(fun, theta, eps=1e-6):
    out = []
    for p in range(52):
        tp, tm = theta.copy(), theta.copy()
        tp[p] += eps
        tm[p] -= eps
        out.append((fun(tp) - fun(tm)) / (2 * eps))
    return np.array(out).T


@pytest.mark.parametrize("which", [1, 2])
def test_hfunc_grad_theta(t3cop, which):
    th = t3cop.parameters

    def h(t):
        b = av.Bicop(t, 0.0)
        return b.hfunc1(GRAD_PTS, "exact") if which == 1 else b.hfunc2(GRAD_PTS, "exact")

    g = t3cop.hfunc1_grad if which == 1 else t3cop.hfunc2_grad
    val, _, gt = g(GRAD_PTS)
    np.testing.assert_allclose(val, h(th), atol=1e-14)
    np.testing.assert_allclose(gt, _fd_theta(h, th), atol=1e-7)


@pytest.mark.parametrize("which", [1, 2])
def test_hfunc_grad_u(t3cop, which):
    f = t3cop.hfunc1 if which == 1 else t3cop.hfunc2
    _, gu, _ = (t3cop.hfunc1_grad if which == 1 else t3cop.hfunc2_grad)(GRAD_PTS)
    for k in range(2):
        e = 1e-7 * np.minimum(GRAD_PTS[:, k], 1 - GRAD_PTS[:, k])
        Pp, Pm = GRAD_PTS.copy(), GRAD_PTS.copy()
        Pp[:, k] += e
        Pm[:, k] -= e
        fd = (f(Pp, "exact") - f(Pm, "exact")) / (2 * e)
        np.testing.assert_allclose(gu[:, k], fd, rtol=1e-5, atol=1e-7)


def test_hfunc_grad_beyond_clip(t3cop):
    # The conditioning value has no effect beyond the clip; the running one acts linearly.
    _, gu, _ = t3cop.hfunc1_grad(np.array([[1e-6, 0.4], [0.4, 1e-6]]))
    assert gu[0, 0] == 0.0
    h = t3cop.hfunc1(np.array([[0.4, 1e-6]]), "exact")[0]
    assert gu[1, 1] == pytest.approx(h / 1e-6, rel=1e-9)


def test_logpdf_grad(t3cop):
    th = t3cop.parameters
    lp, gu, gt = t3cop.logpdf_grad(GRAD_PTS)
    np.testing.assert_allclose(lp, t3cop.logpdf(GRAD_PTS), atol=1e-12)
    np.testing.assert_allclose(gt, _fd_theta(lambda t: av.Bicop(t).logpdf(GRAD_PTS), th), atol=1e-6)
    for k in range(2):
        e = 1e-7 * np.minimum(GRAD_PTS[:, k], 1 - GRAD_PTS[:, k])
        Pp, Pm = GRAD_PTS.copy(), GRAD_PTS.copy()
        Pp[:, k] += e
        Pm[:, k] -= e
        fd = (t3cop.logpdf(Pp) - t3cop.logpdf(Pm)) / (2 * e)
        np.testing.assert_allclose(gu[:, k], fd, rtol=1e-5, atol=1e-6)


def test_logpdf_grad_is_score(t3cop):
    # At the penalised MLE the mean score over the fitting data balances the ridge:
    # mean grad = 2 r * theta, r_p = 1e-6 + (penalty / n) * (j + k)^3 (atoms: penalty / n).
    u = av.to_pseudo_obs(t3())
    n = len(u)
    _, _, gt = t3cop.logpdf_grad(u)
    deg = np.array([j + k for j in range(9) for k in range(9) if 0 < j + k <= 8], dtype=float)
    r = 1e-6 + 3.0 / n * np.concatenate([deg**3, np.ones(8)])
    np.testing.assert_allclose(gt.mean(axis=0), 2 * r * t3cop.parameters, atol=1e-5)


def test_method_validation(t3cop):
    with pytest.raises(ValueError):
        t3cop.hfunc1(np.array([[0.5, 0.5]]), method="exactly")
