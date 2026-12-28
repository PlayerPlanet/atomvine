"""Parity of the C++ sink4 against the numpy prototype (research/fp4/sink4.py)."""

import numpy as np
import pytest

import sink4_cpp as s
from research.sink4.fp4 import cases, sink4 as proto

N_TEST = 50_000


def _data(name, n, seed):
    truth = cases.benchmark_cases()[name]
    ut, lt = truth.sample_with_truth(N_TEST, 10_000 + seed)
    up = np.column_stack([
        np.argsort(np.argsort(truth.sample_with_truth(n, seed + 1)[0][:, j], kind="stable"),
                   kind="stable") + 1.0 for j in range(2)
    ]) / (n + 1.0)
    return up, ut, lt


def _compare_one(name, n, seed):
    up, ut, _ = _data(name, n, seed)
    m = s.fit(up[:, 0], up[:, 1])
    f = proto.fit_data(up)
    # fitted log-density on fresh points
    lc = m.logpdf(ut[:, 0], ut[:, 1])
    lp = f.copula.logpdf(ut)
    assert np.abs(lc - lp).max() < 1e-7, f"{name} n={n}: logpdf diff {np.abs(lc-lp).max()}"
    # margins uniform
    assert m.margin_error < 1e-10, f"{name} n={n}: margin {m.margin_error}"
    # h-functions and their inverses agree with the prototype (the closed-form inversion
    # is ill-conditioned in the tails for heavy-tailed cases, so we compare to the prototype
    # rather than to an absolute 1e-10 round trip, which the prototype itself does not meet).
    r = np.random.default_rng(seed).random((2000, 2))
    h1 = m.hfunc1(r[:, 0], r[:, 1])
    assert np.abs(h1 - f.copula.hfunc1(r)).max() < 1e-9, f"{name} n={n}: hfunc1"
    back1 = m.hinv1(r[:, 0], h1)
    assert np.abs(back1 - f.copula.hinv1(np.column_stack([r[:, 0], f.copula.hfunc1(r)]))).max() < 1e-9
    h2 = m.hfunc2(r[:, 0], r[:, 1])
    assert np.abs(h2 - f.copula.hfunc2(r)).max() < 1e-9, f"{name} n={n}: hfunc2"
    back2 = m.hinv2(h2, r[:, 1])
    assert np.abs(back2 - f.copula.hinv2(np.column_stack([f.copula.hfunc2(r), r[:, 1]]))).max() < 1e-9
    # round trip is exact up to the inversion conditioning (prototype-level)
    assert np.abs(back1 - r[:, 1]).max() < 1e-6
    assert np.abs(back2 - r[:, 0]).max() < 1e-6
    # Newton iteration count within +-2
    assert abs(m.newton_iters - f.iterations) <= 2, (
        f"{name} n={n}: iters cpp={m.newton_iters} proto={f.iterations}")


def _compare_auto(name, n, seed):
    up, _, _ = _data(name, n, seed)
    m = s.fit_auto(up[:, 0], up[:, 1])
    f = proto.fit_auto(proto.basis().grid.counts(up), proto.basis())
    assert (m.lam, m.q) == (f.penalty[0], f.penalty[1]), (
        f"{name} n={n}: cpp ({m.lam},{m.q}) vs proto {f.penalty}")


CASES_N1E3 = ["gaussian", "student", "clayton", "gumbel", "frank", "joe"]
CASES_N1E4 = ["clayton", "gumbel", "mixture-I", "mixture-II"]


@pytest.mark.parametrize("name", CASES_N1E3)
def test_parity_n1e3(name):
    _compare_one(name, 1000, 0)


@pytest.mark.parametrize("name", CASES_N1E4)
def test_parity_n1e4(name):
    _compare_one(name, 10_000, 0)


@pytest.mark.parametrize("name", ["gaussian", "clayton", "mixture-I", "mixture-III"])
def test_fit_auto_same_penalty(name):
    _compare_auto(name, 1000, 0)
    _compare_auto(name, 10_000, 0)


def test_from_params_margins_and_roundtrip():
    up, _, _ = _data("gaussian", 1000, 0)
    m = s.fit(up[:, 0], up[:, 1])
    m2 = s.from_params(m.theta, m.gamma)
    ut = np.random.default_rng(1).random((1000, 2))
    lc = m2.logpdf(ut[:, 0], ut[:, 1])
    lp = m.logpdf(ut[:, 0], ut[:, 1])
    assert np.abs(lc - lp).max() < 1e-7
    assert m2.margin_error < 1e-10
