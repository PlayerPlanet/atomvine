"""Degenerate inputs, thread determinism and the from_params path."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sink4_cpp as S  # noqa: E402


def _valid(m, n=500, roundtrip=True):
    rng = np.random.default_rng(1)
    u, v = rng.random(n), rng.random(n)
    p = m.pdf(u, v)
    assert np.isfinite(p).all() and (p > 0).all()
    assert np.isfinite(m.logpdf(u, v)).all()
    h1, h2 = m.hfunc1(u, v), m.hfunc2(u, v)
    # the closed-form h functions are cumulative sums: allow round-off at the ends
    assert np.all((h1 >= -1e-9) & (h1 <= 1 + 1e-9) & (h2 >= -1e-9) & (h2 <= 1 + 1e-9))
    if roundtrip:  # a saturated copula has plateaus in the h table; the prototype inverts
        # those to the far end of the plateau too, so only normal fits are round-tripped here
        assert np.abs(m.hinv1(u, h1) - v).max() < 1e-9
        assert np.abs(m.hinv2(h2, v) - u).max() < 1e-9
    # uniform margins of the fitted grid
    x = np.linspace(1e-6, 1 - 1e-6, 1001)
    assert np.abs(m.hfunc1(x, np.ones_like(x)) - 1).max() < 1e-9
    assert np.abs(m.hfunc2(np.ones_like(x), x) - 1).max() < 1e-9
    assert np.isfinite(m.theta).all() and np.isfinite(m.gamma).all()


def test_tiny_samples():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 10, 50):
        m = S.fit(rng.random(n), rng.random(n))
        _valid(m)


def test_degenerate_points():
    for x in (0.0, 1.0, 0.5):
        m = S.fit(np.full(64, x), np.full(64, x))
        _valid(m, roundtrip=False)  # a saturated but valid copula


def test_heavy_ties():
    rng = np.random.default_rng(2)
    m = S.fit(np.round(rng.random(300), 1), np.round(rng.random(300), 1))
    _valid(m, roundtrip=False)


def test_extreme_penalties():
    rng = np.random.default_rng(3)
    u, v = rng.random(400), rng.random(400)
    _valid(S.fit(u, v, lam=0.0))
    _valid(S.fit(u, v, lam=1e6))
    _valid(S.fit(u, v, q=0.0))
    _valid(S.fit(u, v, atoms=False))


def test_threads_are_deterministic():
    rng = np.random.default_rng(4)
    u, v = rng.random(2000), rng.random(2000)
    a = S.fit(u, v)
    b = S.fit(u, v, threads=4)
    assert np.array_equal(a.theta, b.theta) and np.array_equal(a.gamma, b.gamma)
    x, y = rng.random(5000), rng.random(5000)
    for fn in ("pdf", "logpdf", "hfunc1", "hfunc2", "hinv1", "hinv2"):
        one = getattr(a, fn)(x, y)
        many = getattr(a, fn)(x, y, threads=8)
        assert np.array_equal(one, many), fn
    fa = S.fit_auto(u, v)
    fb = S.fit_auto(u, v, threads=6)
    assert (fa.lam, fa.q) == (fb.lam, fb.q)
    assert np.array_equal(fa.theta, fb.theta)


def test_from_params():
    m = S.from_params(np.zeros((12, 12)), np.zeros(8))
    assert np.allclose(m.pdf(np.array([0.3, 0.7]), np.array([0.3, 0.7])), 1.0, atol=1e-9)
    rng = np.random.default_rng(5)
    th = rng.standard_normal((12, 12)) * 0.05
    ga = rng.standard_normal(8) * 0.05
    m = S.from_params(th, ga)
    _valid(m)
    assert np.allclose(m.theta, th) and np.allclose(m.gamma, ga)


def test_ordering_of_arguments():
    rng = np.random.default_rng(6)
    u, v = rng.random(1000), rng.random(1000)
    m = S.fit(u, v)
    # hfunc2(u, v) is hfunc1(v, u) with the tables transposed; the fit of (v, u) mirrors it
    back = S.fit(v, u)
    x, y = rng.random(300), rng.random(300)
    assert np.abs(m.pdf(x, y) - back.pdf(y, x)).max() < 1e-9
