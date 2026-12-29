"""Determinism and consistency checks for the optimized core paths.

Covers lazy per-direction h-tables, batch pair evaluation and the tensor-covariance fit
against the reference scalar / non-batched definitions.
"""

import numpy as np
import pytest
from scipy import stats

import atomvine as av
from atomvine import _core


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


def _pool_theta():
    th = [0.0] * 52
    th[1] = 0.30
    th[2] = 0.10
    th[3] = 0.05
    th[44] = 0.20
    th[45] = -0.10
    th[46] = 0.15
    return th


def test_aligned_pool_is_bounded_trimmable_and_reusable():
    import gc

    th = _pool_theta()
    A = _core.PairCopula.log_partition(th)
    pts = np.array([[0.3, 0.6], [0.8, 0.2], [0.15, 0.9]])
    layout = _core.table_layout()
    table_bytes = (layout["run"] + 1) * layout["stride"] * 3 * 8
    old_cap = _core.set_aligned_pool_cap(0)
    try:
        _core.trim_memory_pool(0)
        cap = 2 * table_bytes + 1000
        _core.set_aligned_pool_cap(cap)
        cop = _core.PairCopula(th, A, [], 0)
        out0 = cop.hfunc1(pts, 1)
        extra = []
        for _ in range(4):
            c = _core.PairCopula(th, A, [], 0)
            c.hfunc1(pts, 1)
            extra.append(c)
        del extra
        gc.collect()
        st = _core.aligned_pool_stats()
        assert st["cap_bytes"] == cap
        assert 0 < st["bytes"] <= cap
        assert st["blocks"] <= 2  # cap holds two 2.31 MiB table blocks
        # release_tables frees the copula's tables into the bounded pool
        cop.release_tables()
        gc.collect()
        st = _core.aligned_pool_stats()
        assert 0 < st["bytes"] <= cap
        # trim to keep one block, then everything
        freed = _core.trim_memory_pool(table_bytes)
        st1 = _core.aligned_pool_stats()
        assert freed > 0
        assert st1["bytes"] <= table_bytes
        freed2 = _core.trim_memory_pool(0)
        assert freed2 == st1["bytes"]
        assert _core.aligned_pool_stats()["bytes"] == 0
        # rebuilding after a full trim is bitwise identical
        c2 = _core.PairCopula(th, A, [], 0)
        np.testing.assert_array_equal(c2.hfunc1(pts, 1), out0)
        c2.release_tables()
        del c2, cop
        gc.collect()
        # cap 0 disables caching entirely
        _core.trim_memory_pool(0)
        _core.set_aligned_pool_cap(0)
        c3 = _core.PairCopula(th, A, [], 0)
        np.testing.assert_array_equal(c3.hfunc1(pts, 1), out0)
        c3.release_tables()
        del c3
        gc.collect()
        assert _core.aligned_pool_stats()["bytes"] == 0
    finally:
        _core.trim_memory_pool(0)
        _core.set_aligned_pool_cap(old_cap)


def test_aligned_pool_cap_env_override():
    import os
    import subprocess
    import sys

    code = "from atomvine import _core; print(_core.aligned_pool_stats()['cap_bytes'])"
    env = {**os.environ, "ATOMVINE_POOL_CAP_MIB": "3"}
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    assert int(out.strip()) == 3 * 1024 * 1024


def test_batch_logpdf_and_cdf_are_block_invariant():
    u = _pair_data(1500)
    b = av.Bicop.from_data(u)
    rng = np.random.default_rng(12)
    n = 9000
    pts = rng.random((n, 2))
    lp_full = b.logpdf(pts)
    cdf_full = b.cdf(pts)
    cuts = ((0, 4096), (4096, 8192), (8192, n))
    lp_parts = np.concatenate([b.logpdf(pts[i:j]) for i, j in cuts])
    cdf_parts = np.concatenate([b.cdf(pts[i:j]) for i, j in cuts])
    np.testing.assert_array_equal(lp_full, lp_parts)
    np.testing.assert_array_equal(cdf_full, cdf_parts)
    for sz in (0, 1, 3, 5, 4095, 4097):
        q = pts[:sz]
        lp = b.logpdf(q)
        cd = b.cdf(q)
        assert lp.shape == (sz,)
        assert cd.shape == (sz,)
        np.testing.assert_array_equal(lp, b.logpdf(q))
        np.testing.assert_array_equal(cd, b.cdf(q))
    # generic non-AVX2 kernels follow the same blocked path
    if _core.set_kernels("avx2"):
        try:
            _core.set_kernels("generic")
            np.testing.assert_allclose(b.logpdf(pts[:300]), lp_full[:300], atol=1e-9)
            np.testing.assert_allclose(b.cdf(pts[:300]), cdf_full[:300], atol=1e-9)
        finally:
            _core.set_kernels("avx2")
