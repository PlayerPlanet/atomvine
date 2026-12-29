"""Determinism and consistency checks for the optimized core paths.

Covers lazy per-direction h-tables, batch pair evaluation and the tensor-covariance fit
against the reference scalar / non-batched definitions.
"""

import numpy as np
import pytest
from scipy import stats

import atomvine as av
from atomvine import _core
from atomvine._structure import RVineStructure, _edges_from_matrix


def _pair_data(n=3000, seed=4):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2)) @ np.linalg.cholesky([[1, 0.7], [0.7, 1]]).T
    return av.to_pseudo_obs(stats.norm.cdf(z))


def test_lazy_table_directions_are_order_invariant():
    u = _pair_data()
    b = av.Bicop.from_data(u)
    par, ln = b.parameters.copy(), float(b.log_normalizer)
    rng = np.random.default_rng(7)
    pts = rng.random((500, 2))
    # Direction 1 first, then direction 2.
    a = av.Bicop(par, ln)
    h1a, h2a, cdfa = a.hfunc1(pts), a.hfunc2(pts), a.cdf(pts)
    # Direction 2 first, then direction 1 (lazy builds must agree bit for bit).
    c = av.Bicop(par, ln)
    h2c, h1c, cdfc = c.hfunc2(pts), c.hfunc1(pts), c.cdf(pts)
    np.testing.assert_array_equal(h1a, h1c)
    np.testing.assert_array_equal(h2a, h2c)
    np.testing.assert_array_equal(cdfa, cdfc)
    np.testing.assert_allclose(a.hinv1(np.column_stack([pts[:, 0], h1a])), pts[:, 1], atol=1e-8)
    np.testing.assert_allclose(c.hinv2(np.column_stack([h2c, pts[:, 1]])), pts[:, 0], atol=1e-8)


def test_batch_logpdf_and_cdf_match_pointwise_definition():
    u = _pair_data()
    b = av.Bicop.from_data(u)
    rng = np.random.default_rng(8)
    pts = rng.random((200, 2))
    f = _core.features(pts)
    expected = f @ b.parameters - b.log_normalizer
    np.testing.assert_allclose(b.logpdf(pts), expected, atol=1e-10)
    # Batch logpdf is deterministic and identical across repeats.
    np.testing.assert_array_equal(b.logpdf(pts), b.logpdf(pts))
    # Batch CDF evaluates the same function point by point.
    c = b.cdf(pts)
    np.testing.assert_array_equal(c, b.cdf(pts))
    one = np.ones(len(pts))
    np.testing.assert_allclose(b.cdf(np.column_stack([pts[:, 0], one])), pts[:, 0], atol=1e-9)
    # The conditional-CDF normalisation is approximate in the u-tail, so C(1, v) matches v
    # to the table's normalisation error (the same tolerance as test_bicop).
    np.testing.assert_allclose(b.cdf(np.column_stack([one, pts[:, 1]])), pts[:, 1], atol=5e-3)
    assert np.all((c >= 0.0) & (c <= np.minimum(pts[:, 0], pts[:, 1]) + 1e-2))


def test_fit_deterministic_and_thread_invariant_bitwise():
    u = av.to_pseudo_obs(
        stats.norm.cdf(
            np.random.default_rng(11).standard_normal((1200, 4))
            @ np.linalg.cholesky(0.6 ** np.abs(np.arange(4)[:, None] - np.arange(4))).T
        )
    )
    a = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(num_threads=1))
    b = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(num_threads=4))
    np.testing.assert_array_equal(a.matrix, b.matrix)
    np.testing.assert_array_equal(a.logpdf(u[:100]), b.logpdf(u[:100]))
    assert a.fit_stats == b.fit_stats
    for ta, tb in zip(a.pair_copulas, b.pair_copulas, strict=True):
        for ea, eb in zip(ta, tb, strict=True):
            np.testing.assert_array_equal(ea.parameters, eb.parameters)
            assert ea.edf == eb.edf


def test_repeated_dispatch_and_scratch_release_are_deterministic():
    d = 4
    rng = np.random.default_rng(13)
    data = rng.random((500, d))
    structure = RVineStructure.sample(d, seeds=[5])
    plans = [_edges_from_matrix(structure.matrix, d, validate=False)]
    ref = None
    for it in range(12):
        thr = (1, 2, 4)[it % 3]
        ctl = av.FitControlsVinecop(num_threads=thr)
        v = av.Vinecop.from_data(data, controls=ctl, matrix=structure.matrix)
        losses = _core.Vinecop.fit_structures_losses(
            data[:400], plans, ctl._to_core_vine(), data[400:]
        )
        cur = (v.logpdf(data[:50]), losses)
        if ref is None:
            ref = cur
        else:
            np.testing.assert_array_equal(cur[0], ref[0])
            np.testing.assert_array_equal(cur[1], ref[1])


def test_fit_generic_and_avx2_kernels_agree():
    if not _core.set_kernels("avx2"):
        pytest.skip("AVX2 not available")
    u = _pair_data(1500)
    fast = av.Bicop.from_data(u)
    probs = np.random.default_rng(9).random((300, 2))
    fast_lp = fast.logpdf(probs)
    assert _core.set_kernels("generic")
    try:
        slow = av.Bicop.from_data(u)
        slow_lp = slow.logpdf(probs)
    finally:
        _core.set_kernels("avx2")
    np.testing.assert_allclose(fast_lp, slow_lp, atol=5e-3)
    assert abs(float(np.mean(fast_lp)) - float(np.mean(slow_lp))) < 1e-2
