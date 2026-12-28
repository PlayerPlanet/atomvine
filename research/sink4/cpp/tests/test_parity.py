"""Parity of sink4_cpp with the numpy prototype (research/fp4).

Run from the repository root:  uv run --no-sync python -m pytest research/sink4_cpp/tests -q

Every fitted model is compared against `research.fp4.sink4.fit` on the same binned counts:
log-density on fresh draws (< 1e-7 absolute), the density matrix at the nodes (< 1e-9
relative), the chosen penalty of fit_auto, the Newton iteration count (+-2), exactly uniform
margins (< 1e-10), the closed-form h-functions and inverses (< 1e-10) and their round trip.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import atomvine as av  # noqa: E402
import sink4_cpp as S  # noqa: E402
from research.sink4.fp4 import cases, sink4  # noqa: E402

CASES = ["gaussian", "student", "clayton", "mixture-II"]
NS = [1000, 10_000]
SEED = 0
_cache = {}


def data(name, n):
    key = (name, n)
    if key not in _cache:
        truth = cases.benchmark_cases()[name]
        up = av.to_pseudo_obs(truth.sample_with_truth(n, SEED + 1)[0])
        ut, _ = truth.sample_with_truth(4000, 10_000 + SEED)
        ut = np.clip(ut, 1e-12, 1 - 1e-12)
        _cache[key] = (up, ut)
    return _cache[key]


@pytest.fixture(scope="module", params=[(c, n) for c in CASES for n in NS])
def fitted(request):
    name, n = request.param
    up, ut = data(name, n)
    bs = sink4.basis()
    proto = sink4.fit(bs.grid.counts(up), bs)
    ours = S.fit(up[:, 0], up[:, 1])
    return name, n, proto, ours, ut, bs


def test_fit_logpdf(fitted):
    name, n, proto, ours, ut, _ = fitted
    lf0 = proto.copula.logpdf(ut)
    lf1 = ours.logpdf(ut[:, 0], ut[:, 1])
    err = np.abs(lf0 - lf1).max()
    assert err < 1e-7, f"{name} n={n}: max |logpdf - prototype| = {err:.3e}"


def test_fit_density_matrix(fitted):
    name, n, proto, ours, ut, bs = fitted
    g = bs.grid
    uu, vv = np.meshgrid(g.u, g.u, indexing="ij")
    d1 = ours.pdf(uu.ravel(), vv.ravel()).reshape(g.M, g.M)
    err = np.abs(d1 / proto.copula.D - 1).max()
    assert err < 1e-9, f"{name} n={n}: max relative density error = {err:.3e}"


def test_newton_iterations(fitted):
    name, n, proto, ours, ut, bs = fitted
    assert abs(ours.newton_iters - proto.iterations) <= 2, (
        f"{name} n={n}: {ours.newton_iters} vs {proto.iterations}")


def test_margins_uniform(fitted):
    name, n, proto, ours, ut, bs = fitted
    g = bs.grid
    u = np.linspace(1e-6, 1 - 1e-6, 4001)
    e1 = np.abs(ours.hfunc1(u, np.ones_like(u)) - 1).max()
    e2 = np.abs(ours.hfunc2(np.ones_like(u), u) - 1).max()
    assert e1 < 1e-10 and e2 < 1e-10, f"{name} n={n}: margins {e1:.2e} {e2:.2e}"


def test_hfunctions_match_prototype(fitted):
    name, n, proto, ours, ut, bs = fitted
    c = proto.copula
    h1a, h1b = ours.hfunc1(ut[:, 0], ut[:, 1]), c.hfunc1(ut)
    h2a, h2b = ours.hfunc2(ut[:, 0], ut[:, 1]), c.hfunc2(ut)
    q = np.random.default_rng(7).random(len(ut))
    i1a, i1b = ours.hinv1(ut[:, 0], q), c.hinv1(np.column_stack([ut[:, 0], q]))
    i2a, i2b = ours.hinv2(q, ut[:, 1]), c.hinv2(np.column_stack([q, ut[:, 1]]))
    for got, want in ((h1a, h1b), (h2a, h2b), (i1a, i1b), (i2a, i2b)):
        assert np.abs(got - want).max() < 1e-10


def test_hinv_roundtrip(fitted):
    name, n, proto, ours, ut, bs = fitted
    h1 = ours.hfunc1(ut[:, 0], ut[:, 1])
    h2 = ours.hfunc2(ut[:, 0], ut[:, 1])
    e1 = np.abs(ours.hinv1(ut[:, 0], h1) - ut[:, 1]).max()
    e2 = np.abs(ours.hinv2(h2, ut[:, 1]) - ut[:, 0]).max()
    assert e1 < 1e-10 and e2 < 1e-10, f"{name} n={n}: round trip {e1:.2e} {e2:.2e}"


@pytest.fixture(scope="module", params=[(c, n) for c in CASES for n in NS])
def fitted_auto(request):
    name, n = request.param
    up, ut = data(name, n)
    bs = sink4.basis()
    proto = sink4.fit_auto(bs.grid.counts(up), bs)
    ours = S.fit_auto(up[:, 0], up[:, 1])
    return name, n, proto, ours, ut


def test_fit_auto_penalty(fitted_auto):
    name, n, proto, ours, ut = fitted_auto
    assert (ours.lam, ours.q) == proto.penalty, (
        f"{name} n={n}: chose ({ours.lam}, {ours.q}) not {proto.penalty}")
    assert abs(ours.newton_iters - proto.iterations) <= 2


def test_fit_auto_logpdf(fitted_auto):
    name, n, proto, ours, ut = fitted_auto
    lf0 = proto.copula.logpdf(ut)
    lf1 = ours.logpdf(ut[:, 0], ut[:, 1])
    err = np.abs(lf0 - lf1).max()
    assert err < 1e-7, f"{name} n={n}: max |logpdf - prototype| = {err:.3e}"


def test_fit_auto_aic(fitted_auto):
    name, n, proto, ours, ut = fitted_auto
    assert abs(ours.aic - proto.aic) < 1e-6 * max(1.0, abs(proto.aic))


def test_noatoms_matches_prototype():
    up, ut = data("clayton", 1000)
    bs = sink4.basis()
    proto = sink4.fit(bs.grid.counts(up), bs, atoms=False)
    ours = S.fit(up[:, 0], up[:, 1], atoms=False)
    err = np.abs(proto.copula.logpdf(ut) - ours.logpdf(ut[:, 0], ut[:, 1])).max()
    assert err < 1e-7
    assert abs(ours.newton_iters - proto.iterations) <= 2


def test_from_params_roundtrip():
    name, n = "mixture-II", 1000
    up, ut = data(name, n)
    ours = S.fit(up[:, 0], up[:, 1])
    again = S.from_params(ours.theta, ours.gamma)
    e = np.abs(again.logpdf(ut[:, 0], ut[:, 1]) - ours.logpdf(ut[:, 0], ut[:, 1])).max()
    assert e < 1e-9
    u = np.linspace(1e-6, 1 - 1e-6, 2001)
    assert np.abs(again.hfunc1(u, np.ones_like(u)) - 1).max() < 1e-10
    assert np.abs(again.hfunc2(np.ones_like(u), u) - 1).max() < 1e-10


def test_theta_shapes_and_scalars():
    up, _ = data("gaussian", 1000)
    m = S.fit(up[:, 0], up[:, 1])
    assert m.theta.shape == (12, 12) and m.gamma.shape == (8,)
    assert m.alpha.shape == (61,) and m.beta.shape == (61,)
    assert np.isfinite(m.theta).all() and np.isfinite(m.gamma).all()
    assert (m.lam, m.q) == (3.0, 4.0)
    assert np.isfinite(m.loglik) and np.isfinite(m.aic)
    assert m.newton_iters >= 1
