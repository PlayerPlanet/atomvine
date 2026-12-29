"""Tests for random-search structure learning: sampler, fixed fits, MCS and select_structure."""

from __future__ import annotations

from collections import Counter
from statistics import NormalDist

import numpy as np
import pytest
from scipy import stats

import atomvine as av
from atomvine import _core
from atomvine._search import _da_mcs_marg
from atomvine._structure import _edges_from_matrix, _sampling_key
from atomvine._vinecop import _structure_from_matrix


def ar1(n, d, rho=0.6, seed=0):
    rng = np.random.default_rng(seed)
    z = np.empty((n, d))
    z[:, 0] = rng.standard_normal(n)
    for j in range(1, d):
        z[:, j] = rho * z[:, j - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return stats.norm.cdf(z)


# ---- uniform R-vine sampler ------------------------------------------------------------------


@pytest.mark.parametrize("d", [2, 3, 4, 5, 8])
def test_sample_valid_and_reproducible(d):
    for seed in (0, 7):
        s = av.RVineStructure.sample(d, seeds=[seed])
        assert s.dim == d and s.trunc_lvl == d - 1
        assert np.array_equal(s.matrix, av.RVineStructure.sample(d, seeds=[seed]).matrix)
        M = s.matrix
        diag = [M[d - 1 - e, e] for e in range(d)]
        assert sorted(diag) == list(range(1, d + 1))
        for e in range(d):
            col = M[: d - e, e]
            assert len(set(col.tolist())) == len(col)
            assert np.all(M[d - e :, e] == 0)
        edges = _edges_from_matrix(M, d)
        assert len(edges) == d - 1
        assert [len(tree) for tree in edges] == [d - 1 - t for t in range(d - 1)]
    if d >= 4:
        a = av.RVineStructure.sample(d, seeds=[1]).matrix
        b = av.RVineStructure.sample(d, seeds=[2]).matrix
        assert not np.array_equal(a, b)


def test_sample_natural_order_and_alias():
    s = av.RVineStructure.sample(6, natural_order=True, seeds=[3])
    M = s.matrix
    d = 6
    assert [M[d - 1 - e, e] for e in range(d)] == list(range(1, d + 1))
    a = av.RVineStructure.sample(5, seeds=[11])
    b = av.RVineStructure.simulate(5, seeds=[11])
    assert a == b
    assert a.matrix is not b.matrix  # matrix returns a copy


def test_sample_uniform_d4():
    # Total labelled R-vines on 4 variables: 4! * 2^((4-3)(4-2)/2) = 48.
    counts = Counter()
    n = 4800
    for i in range(n):
        counts[av.RVineStructure.sample(4, seeds=[10_000 + i]).matrix.tobytes()] += 1
    assert len(counts) == 48
    obs = np.array(list(counts.values()), dtype=float)
    p = stats.chisquare(obs).pvalue
    assert p > 0.01, p


def test_sample_natural_order_d4_has_two_uniform_structures():
    counts = Counter(
        av.RVineStructure.sample(4, natural_order=True, seeds=[20_000 + i]).matrix.tobytes()
        for i in range(2000)
    )
    assert len(counts) == 2
    assert stats.chisquare(list(counts.values())).pvalue > 0.01


def test_sample_errors():
    with pytest.raises(ValueError):
        av.RVineStructure.sample(1)
    with pytest.raises(TypeError):
        av.RVineStructure.sample(4.0)
    with pytest.raises(ValueError):
        av.RVineStructure.sample(4, seeds=[-1])
    with pytest.raises(TypeError):
        av.RVineStructure.sample(4, seeds=["x"])


def test_from_matrix_and_errors():
    s = av.RVineStructure.sample(5, seeds=[4])
    assert av.RVineStructure.from_matrix(s.matrix) == s
    # pyvinecopulib accepts our sampled matrices and vice versa
    pv = pytest.importorskip("pyvinecopulib")
    p = pv.RVineStructure.sample(5, natural_order=False, seeds=[12])
    r = av.RVineStructure.from_matrix(p.matrix)
    pv.RVineStructure.from_matrix(r.matrix.astype(np.uint64))
    assert r.dim == 5

    for bad in [
        np.zeros((3, 3)),
        np.array([[1.5, 2.0], [0, 1.0]]),
        np.array([[2, 2], [2, 0]]),
        np.array([[2, 2, 0], [1, 1, 0], [1, 0, 0]]),  # zeros in the tree-0 block
    ]:
        with pytest.raises(ValueError):
            av.RVineStructure.from_matrix(bad)
    with pytest.raises(ValueError):
        av.RVineStructure.from_matrix(np.zeros((4, 4)))
    with pytest.raises(ValueError):
        av.RVineStructure(np.zeros((4, 4)))
    # Entries below the anti-diagonal must be zero.
    M = av.RVineStructure.sample(4, seeds=[5]).matrix
    M[-1, 1] = 1
    with pytest.raises(ValueError):
        av.RVineStructure.from_matrix(M)

    # Basic matrix constraints hold, but the proximity condition fails in the last tree.
    invalid = np.array([[2, 2, 4, 4], [4, 1, 2, 0], [3, 3, 0, 0], [1, 0, 0, 0]])
    with pytest.raises(ValueError, match="proximity"):
        av.RVineStructure.from_matrix(invalid)
    with pytest.raises(ValueError, match="valid R-vine"):
        av.Vinecop.from_data(
            np.random.default_rng(0).random((100, 4)),
            matrix=invalid,
        )


# ---- fixed-structure fits and C++ batch fitting ---------------------------------------------


@pytest.fixture(scope="module")
def fit_data():
    return ar1(600, 4, seed=0)


@pytest.fixture(scope="module")
def dissmann_vine(fit_data):
    return av.Vinecop.from_data(fit_data, controls=av.FitControlsVinecop(num_threads=2))


def test_fixed_structure_reproduces_dissmann_bitwise(fit_data, dissmann_vine):
    s = av.RVineStructure.from_matrix(dissmann_vine.matrix)
    ctl = av.FitControlsVinecop(num_threads=2)
    a = av.Vinecop.from_data(fit_data, controls=ctl, matrix=dissmann_vine.matrix)
    b = av.Vinecop.from_data(fit_data, controls=ctl, structure=s)
    for v in (a, b):
        assert _sampling_key(v.matrix, 4, 3) == _sampling_key(dissmann_vine.matrix, 4, 3)
        np.testing.assert_array_equal(
            v.logpdf(fit_data[:100]), dissmann_vine.logpdf(fit_data[:100])
        )
        assert v.fit_stats["train_mean_loglik"] == dissmann_vine.fit_stats["train_mean_loglik"]
    for t in range(3):
        for e in range(3 - t):
            np.testing.assert_array_equal(
                a.get_pair_copula(t, e).parameters, b.get_pair_copula(t, e).parameters
            )


def test_fixed_structure_truncation(fit_data, dissmann_vine):
    s = av.RVineStructure.from_matrix(dissmann_vine.matrix)
    ctl = av.FitControlsVinecop(trunc_lvl=2, num_threads=2)
    a = av.Vinecop.from_data(fit_data, controls=ctl, structure=s)
    b = av.Vinecop.from_data(fit_data, controls=ctl, matrix=dissmann_vine.matrix)
    assert a.trunc_lvl == 2
    np.testing.assert_array_equal(a.logpdf(fit_data[:100]), b.logpdf(fit_data[:100]))
    assert a.npars == b.npars


def test_fixed_structure_accepts_pyvinecopulib_object_and_rejects_both(fit_data, dissmann_vine):
    pv = pytest.importorskip("pyvinecopulib")
    ps = pv.RVineStructure.from_matrix(dissmann_vine.matrix.astype(np.uint64))
    a = av.Vinecop.from_data(fit_data, structure=ps)
    b = av.Vinecop.from_data(fit_data, matrix=dissmann_vine.matrix)
    np.testing.assert_array_equal(a.logpdf(fit_data[:100]), b.logpdf(fit_data[:100]))
    with pytest.raises(ValueError):
        av.Vinecop.from_data(fit_data, structure=ps, matrix=dissmann_vine.matrix)
    with pytest.raises(TypeError):
        av.Vinecop.from_data(fit_data, structure=object())


def test_batch_fit_matches_fixed_select_and_is_thread_invariant(fit_data, dissmann_vine):
    s = dissmann_vine.matrix
    u_train, u_val = fit_data[:450], fit_data[450:]
    plans = [_structure_from_matrix(s, 4), _structure_from_matrix(s, 4)]
    ctl_core = av.FitControlsVinecop(num_threads=1)._to_core_vine()
    cores1, losses1 = _core.Vinecop.fit_structures(u_train, plans, ctl_core, u_val)
    ctl_core4 = av.FitControlsVinecop(num_threads=4)._to_core_vine()
    cores4, losses4 = _core.Vinecop.fit_structures(u_train, plans, ctl_core4, u_val)
    np.testing.assert_array_equal(losses1, losses4)
    ref = av.Vinecop.from_data(u_train, controls=av.FitControlsVinecop(num_threads=1), matrix=s)
    ref_lp = ref.logpdf(u_val)
    np.testing.assert_array_equal(losses1[:, 0], -ref_lp)
    np.testing.assert_array_equal(losses1[:, 1], -ref_lp)
    for c1, c4 in zip(cores1, cores4, strict=True):
        v1, v4 = av.Vinecop(c1), av.Vinecop(c4)
        np.testing.assert_array_equal(v1.logpdf(u_val), ref_lp)
        np.testing.assert_array_equal(v4.logpdf(u_val), ref_lp)
        np.testing.assert_array_equal(v1.matrix, s)
        assert v1.fit_stats == ref.fit_stats


def test_batch_fit_losses_only_chunked_candidates_bitwise(fit_data, dissmann_vine):
    u_train, u_val = fit_data[:450], fit_data[450:]
    # More candidates than the adaptive chunk size (8-16) exercises chunk boundaries.
    matrices = [dissmann_vine.matrix] + [
        av.RVineStructure.sample(4, seeds=[100 + i]).matrix for i in range(19)
    ]
    structures = [av.RVineStructure.from_matrix(m) for m in matrices]
    plans = [_edges_from_matrix(m, 4, validate=False) for m in matrices]
    ctl1 = av.FitControlsVinecop(num_threads=1)
    ctl4 = av.FitControlsVinecop(num_threads=4)
    cores1, losses1 = _core.Vinecop.fit_structures(
        u_train, plans, ctl1._to_core_vine(), u_val
    )
    cores4, losses4 = _core.Vinecop.fit_structures(
        u_train, plans, ctl4._to_core_vine(), u_val
    )
    lite1 = _core.Vinecop.fit_structures_losses(u_train, plans, ctl1._to_core_vine(), u_val)
    lite4 = _core.Vinecop.fit_structures_losses(u_train, plans, ctl4._to_core_vine(), u_val)
    np.testing.assert_array_equal(losses1, losses4)
    np.testing.assert_array_equal(losses1, lite1)
    np.testing.assert_array_equal(losses1, lite4)
    assert len(cores1) == len(cores4) == len(plans)
    for k in (0, 15, 19):
        ref = av.Vinecop.from_data(u_train, controls=ctl4, structure=structures[k])
        got = av.Vinecop(cores4[k])
        np.testing.assert_array_equal(got.logpdf(u_val), ref.logpdf(u_val))
        np.testing.assert_array_equal(losses4[:, k], -ref.logpdf(u_val))
        assert got.fit_stats == ref.fit_stats


def test_batch_fit_mixed_structures_matches_fixed_select(fit_data, dissmann_vine):
    u_train, u_val = fit_data[:450], fit_data[450:]
    matrices = [
        dissmann_vine.matrix,
        av.RVineStructure.sample(4, seeds=[1]).matrix,
        av.RVineStructure.sample(4, seeds=[2]).matrix,
    ]
    structures = [av.RVineStructure.from_matrix(m) for m in matrices]
    plans = [_edges_from_matrix(m, 4, validate=False) for m in matrices]
    ctl = av.FitControlsVinecop(num_threads=2)
    cores, losses = _core.Vinecop.fit_structures(u_train, plans, ctl._to_core_vine(), u_val)
    for k, s in enumerate(structures):
        ref = av.Vinecop.from_data(u_train, controls=ctl, structure=s)
        got = av.Vinecop(cores[k])
        np.testing.assert_array_equal(got.logpdf(u_val), ref.logpdf(u_val))
        np.testing.assert_array_equal(losses[:, k], -ref.logpdf(u_val))
        assert got.fit_stats == ref.fit_stats
        assert _sampling_key(got.matrix, 4, 3) == _sampling_key(s.matrix, 4, 3)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_batch_fit_sink4_matches_fixed_select(fit_data):
    from atomvine.experimental import FitControlsSink4

    u = fit_data[:300]
    u_val = fit_data[300:350]
    ctl = av.FitControlsVinecop(
        num_threads=2,
        family_set=("atoms8", "sink4"),
        sink4_controls=FitControlsSink4(auto=False, lam=3.0, q=4.0),
    )
    v = av.Vinecop.from_data(u, controls=ctl)
    s = av.RVineStructure.from_matrix(v.matrix)
    ref = av.Vinecop.from_data(u, controls=ctl, matrix=v.matrix)
    ctl_core = av.FitControlsVinecop(
        num_threads=2,
        family_set=("atoms8", "sink4"),
        sink4_controls=FitControlsSink4(auto=False, lam=3.0, q=4.0),
    )._to_core_vine()
    cores, losses = _core.Vinecop.fit_structures(
        u, [_edges_from_matrix(s.matrix, 4)], ctl_core, u_val
    )
    lite = _core.Vinecop.fit_structures_losses(
        u, [_edges_from_matrix(s.matrix, 4)], ctl_core, u_val
    )
    np.testing.assert_array_equal(lite, losses)
    got = av.Vinecop(cores[0])
    np.testing.assert_array_equal(losses[:, 0], -ref.logpdf(u_val))
    np.testing.assert_array_equal(got.logpdf(u_val), ref.logpdf(u_val))
    assert got.families == ref.families
    assert got.fit_stats == ref.fit_stats


# ---- DA-MCS-marg confidence set ---------------------------------------------------------------


def naive_da_mcs(losses, alpha):
    L = np.asarray(losses, float)
    n, M = L.shape
    if M == 0:
        return np.array([], dtype=int)
    if M == 1:
        return np.array([0], dtype=int)
    h = n // 2
    L1, L2 = L[:h], L[h:]
    out = []
    z = NormalDist().inv_cdf(1.0 - alpha)
    for r in range(M):
        mhat = min((m for m in range(M) if m != r), key=lambda m: (float(L1[:, m].sum()), m))
        delta = L2[:, r] - L2[:, mhat]
        mean = float(delta.mean())
        var = float(((delta - mean) ** 2).sum() / (len(delta) - 1))
        if var == 0.0:
            stat = 0.0 if mean <= 0.0 else np.inf
        else:
            stat = np.sqrt(len(delta)) * mean / np.sqrt(var)
        if stat <= z:
            out.append(r)
    return np.asarray(out, dtype=int)


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2, 0.5])
def test_da_mcs_matches_naive_reference(alpha):
    rng = np.random.default_rng(42)
    for n, M in [(4, 2), (5, 3), (20, 6), (31, 8), (60, 5)]:
        L = rng.normal(size=(n, M))
        if M >= 3:
            L = np.round(L, 1)  # ties in the selection half
        np.testing.assert_array_equal(_da_mcs_marg(L, alpha), naive_da_mcs(L, alpha))


def test_da_mcs_edge_cases():
    np.testing.assert_array_equal(_da_mcs_marg(np.zeros((10, 4)), 0.05), [0, 1, 2, 3])
    # Candidate 0 dominates by a constant gap every row: zero variance in differences.
    L = np.ones((12, 3))
    L[:, 0] = 0.0
    np.testing.assert_array_equal(_da_mcs_marg(L, 0.05), [0])
    np.testing.assert_array_equal(_da_mcs_marg(np.ones((8, 1)), 0.05), [0])
    np.testing.assert_array_equal(_da_mcs_marg(np.empty((8, 0)), 0.05), [])
    for bad_alpha in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            _da_mcs_marg(np.ones((8, 2)), bad_alpha)
    with pytest.raises(ValueError):
        _da_mcs_marg(np.ones((2, 2)), 0.05)
    with pytest.raises(ValueError):
        _da_mcs_marg(np.array([[0.0, np.nan], [1.0, 2.0], [2.0, 3.0]]), 0.05)
    with pytest.raises(ValueError):
        _da_mcs_marg(np.ones(5), 0.05)


# ---- select_structure --------------------------------------------------------------------------


def test_select_structure_basic():
    u = ar1(800, 4, seed=1)
    ctl = av.FitControlsVinecop(num_threads=2)
    res = av.select_structure(u, n_structures=5, controls=ctl, seed=3)
    assert isinstance(res, av.StructureSearchResult)
    assert len(res.structures) == 5
    assert res.losses.shape == (200, 5)
    assert res.losses.dtype == np.float64
    assert np.all(np.isfinite(res.losses))
    assert res.best_index == int(np.argmin(res.losses.mean(axis=0)))
    assert res.mcs is not None and res.mcs.dtype.kind == "i"
    assert np.all((0 <= res.mcs) & (res.mcs < 5))
    assert isinstance(res.dissmann_in_mcs, bool)
    assert res.best.dim == 4 and res.best.trunc_lvl == 3
    assert _sampling_key(res.best.matrix, 4, 3) == _sampling_key(
        res.structures[res.best_index].matrix, 4, 3
    )
    # Candidate 0 is the Dissmann structure on the training split; the others are valid vines.
    assert all(isinstance(s, av.RVineStructure) for s in res.structures)
    for s in res.structures:
        _edges_from_matrix(s.matrix, 4)
    # The final model must have a sane held-out likelihood on the AR(1) DGP.
    u_test = ar1(5000, 4, seed=99)
    assert np.mean(res.best.logpdf(u_test)) > 0.5


def test_select_structure_threads_reproducible():
    u = ar1(500, 4, seed=2)
    a = av.select_structure(
        u, n_structures=4, controls=av.FitControlsVinecop(num_threads=1), seed=8
    )
    b = av.select_structure(
        u, n_structures=4, controls=av.FitControlsVinecop(num_threads=4), seed=8
    )
    assert [s.matrix.tolist() for s in a.structures] == [s.matrix.tolist() for s in b.structures]
    np.testing.assert_array_equal(a.losses, b.losses)
    np.testing.assert_array_equal(a.mcs, b.mcs)
    assert a.dissmann_in_mcs == b.dissmann_in_mcs
    assert a.best_index == b.best_index
    np.testing.assert_array_equal(a.best.logpdf(u[:100]), b.best.logpdf(u[:100]))
    c = av.select_structure(
        u, n_structures=4, controls=av.FitControlsVinecop(num_threads=2), seed=9
    )
    assert [s.matrix.tolist() for s in a.structures] != [s.matrix.tolist() for s in c.structures]


def test_select_structure_dissmann_dedup_and_alpha_none():
    u = ar1(500, 4, seed=4)
    one = av.select_structure(
        u,
        n_structures=1,
        mcs_alpha=0.05,
        controls=av.FitControlsVinecop(num_threads=2),
        seed=1,
    )
    assert len(one.structures) == 1
    assert one.dissmann_in_mcs is True  # the only candidate is the Dissmann structure
    no_diss = av.select_structure(
        u,
        n_structures=3,
        include_dissmann=False,
        mcs_alpha=None,
        controls=av.FitControlsVinecop(num_threads=2),
        seed=1,
    )
    assert len(no_diss.structures) == 3
    assert no_diss.mcs is None
    assert no_diss.dissmann_in_mcs is False
    assert no_diss.losses.shape == (125, 3)


def test_select_structure_truncation_dedup():
    u = ar1(500, 4, seed=5)
    res = av.select_structure(
        u,
        n_structures=20,
        trunc_lvl=1,
        include_dissmann=False,
        controls=av.FitControlsVinecop(num_threads=2),
        seed=2,
    )
    # A 4-variable R-vine has 4^(4-2) = 16 labelled spanning trees for tree 1.
    assert len(res.structures) == 16
    keys = {_sampling_key(s.matrix, 4, 1) for s in res.structures}
    assert len(keys) == 16
    assert res.best.trunc_lvl == 1
    assert res.losses.shape == (125, 16)
    assert res.mcs is not None and len(res.mcs) >= 1
    assert res.best.npars <= 52 * 3


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_select_structure_sink4_family():
    from atomvine.experimental import FitControlsSink4

    u = ar1(300, 3, seed=10)
    ctl = av.FitControlsVinecop(
        num_threads=2,
        family_set=("atoms8", "sink4"),
        sink4_controls=FitControlsSink4(auto=False, lam=3.0, q=4.0),
    )
    res = av.select_structure(
        u,
        n_structures=2,
        include_dissmann=False,
        mcs_alpha=None,
        refit=False,
        controls=ctl,
        seed=0,
    )
    assert len(res.structures) == 2
    assert res.losses.shape == (75, 2)
    assert np.all(np.isfinite(res.losses))
    assert res.best.dim == 3
    assert np.all(np.isfinite(res.best.logpdf(u[:20])))


def test_select_structure_refit_false():
    u = ar1(400, 3, seed=6)
    res = av.select_structure(
        u,
        n_structures=2,
        refit=False,
        controls=av.FitControlsVinecop(num_threads=2),
        seed=0,
    )
    assert res.best.dim == 3
    assert res.best.logpdf(u[:50]).shape == (50,)
    assert np.all(np.isfinite(res.best.logpdf(u[:50])))


def test_select_structure_refit_false_best_matches_validation_loss_column():
    u = ar1(400, 3, seed=6)
    seed = 0
    res = av.select_structure(
        u,
        n_structures=5,
        refit=False,
        controls=av.FitControlsVinecop(num_threads=2),
        seed=seed,
    )
    n = u.shape[0]
    n_val = int(np.floor(0.25 * n))
    perm = np.random.default_rng(np.random.SeedSequence([seed, 0x5EED])).permutation(n)
    u_val = np.ascontiguousarray(u[perm[n - n_val :]])
    np.testing.assert_array_equal(-res.best.logpdf(u_val), res.losses[:, res.best_index])


def test_select_structure_errors():
    u = ar1(300, 3, seed=7)
    with pytest.raises(ValueError):
        av.select_structure(u, sampler="random_weighted")
    with pytest.raises(ValueError):
        av.select_structure(u, n_structures=0)
    with pytest.raises(TypeError):
        av.select_structure(u, n_structures=2.0)
    with pytest.raises(ValueError):
        av.select_structure(u, holdout=0.0)
    with pytest.raises(ValueError):
        av.select_structure(u, holdout=1.0)
    with pytest.raises(ValueError):
        av.select_structure(u, holdout=0.99)  # fewer than 10 training rows
    with pytest.raises(ValueError):
        av.select_structure(u, mcs_alpha=0.0)
    with pytest.raises(ValueError):
        av.select_structure(u, mcs_alpha=1.2)
    with pytest.raises(ValueError):
        av.select_structure(u, seed=-1)
    with pytest.raises(TypeError):
        av.select_structure(u, seed=1.5)
    with pytest.raises(ValueError):
        av.select_structure(u, trunc_lvl=-1)
    with pytest.raises(TypeError):
        av.select_structure(u, controls=object())
    with pytest.raises(ValueError):
        av.select_structure(np.random.default_rng(0).random((100, 1)))
    with pytest.raises(ValueError):
        av.select_structure(np.ones((100, 3)) * 2)
    with pytest.raises(ValueError):
        av.select_structure(np.full((100, 3), np.nan))
