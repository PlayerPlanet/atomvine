"""Vines with sink4 edges (experimental): family selection, evaluation, serialisation."""

import json
import pathlib
import warnings

import numpy as np
import pytest
from scipy import stats

import atomvine as av

with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    from atomvine.experimental import ExperimentalWarning, FitControlsSink4, Sink4Bicop

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

DATA = pathlib.Path(__file__).parent / "data"
D = 4


def gumbel_pair(rng, n, theta):
    """Gumbel copula sample (Marshall-Olkin with a positive stable frailty, Kanter's formula)."""
    a = 1.0 / theta
    U = rng.uniform(0, np.pi, n)
    W = rng.exponential(size=n)
    S = np.sin(a * U) / np.sin(U) ** (1 / a) * (np.sin((1 - a) * U) / W) ** ((1 - a) / a)
    E = rng.exponential(size=(n, 2))
    return np.exp(-((E / S[:, None]) ** a))


def odd_data(n, seed):
    """x0 - x1 Gumbel(4), x1 - x2 an X shape (no monotone dependence), x2 - x3 Gaussian."""
    rng = np.random.default_rng(seed)
    g = gumbel_pair(rng, n, 4.0)
    z1 = stats.norm.ppf(g[:, 1])
    s = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    z2 = s * 0.85 * z1 + np.sqrt(1 - 0.85**2) * rng.standard_normal(n)
    z3 = 0.5 * z2 + np.sqrt(0.75) * rng.standard_normal(n)
    return av.to_pseudo_obs(np.column_stack([g[:, 0], z1, z2, z3]))


def controls(**kw):
    kw.setdefault("num_threads", 2)
    return av.FitControlsVinecop(**kw)


@pytest.fixture(scope="module")
def u():
    return odd_data(3000, seed=0)


@pytest.fixture(scope="module")
def mixed(u):
    """A vine with ATOMS8, sink4 and independence edges in a checkerboard (deterministic).

    Fitted twice with the same structure, ATOMS8 only and sink4 only, and the edges combined:
    with a fixed structure both fits have the same edge list.
    """
    a = av.Vinecop.from_data(u, controls(selection_criterion="loglik"))
    s = av.Vinecop.from_data(
        u, controls(selection_criterion="loglik", family_set=("sink4",)), matrix=a.matrix
    )
    da, ds = a.to_dict(), s.to_dict()
    assert da["format"] == "atomvine.Vinecop/1" and ds["format"] == "atomvine.Vinecop/2"
    out = json.loads(json.dumps(ds))
    for t, tree in enumerate(out["trees"]):
        for k, e in enumerate(tree):
            ea = da["trees"][t][k]
            assert (ea["a"], ea["b"], ea["s"]) == (e["a"], e["b"], e["s"])
            if (t + k) % 2 == 1:
                for key in ("edf", "mean_loglik"):
                    e.pop(key)
                e["family"] = "atoms8"
                e["pair_copula"] = ea["pair_copula"]
    out["trees"][1][1 % len(out["trees"][1])] |= {
        "family": "atoms8",
        "pair_copula": {"family": "atoms8", "parameters": [0.0] * 52, "log_normalizer": 0.0},
    }
    for key in ("edf", "mean_loglik"):
        out["trees"][1][1].pop(key, None)
    return av.Vinecop.from_dict(out)


def test_default_is_unchanged(u):
    v = av.Vinecop.from_data(u, controls())
    assert set(sum(v.families, [])) <= {"atoms8", "indep"}
    assert isinstance(v.npars, int)
    assert v.to_dict()["format"] == "atomvine.Vinecop/1"
    explicit = av.Vinecop.from_data(u, controls(family_set=("atoms8",)))
    assert explicit.to_dict() == v.to_dict()


def test_mixed_fixture_has_every_family(mixed):
    fams = sum(mixed.families, [])
    assert {"atoms8", "sink4", "indep"} <= set(fams)
    assert isinstance(mixed.npars, float)
    assert "sink4 edges" in repr(mixed)


def test_sink4_only_vine(u):
    v = av.Vinecop.from_data(u, controls(family_set=("sink4",)))
    assert set(sum(v.families, [])) <= {"sink4", "indep"}
    assert "sink4" in v.families[0]
    pc = v.get_pair_copula(0, 0)
    assert isinstance(pc, Sink4Bicop)
    assert pc.edf > 0
    # npars counts the effective degrees of freedom of the sink4 edges.
    edfs = [e.sink4_edf for tree in v._v.trees for e in tree if e.family == 1]
    assert v.npars == pytest.approx(sum(edfs))
    x = u[:500]
    assert v.aic(x) == pytest.approx(-2 * v.loglik(x) + 2 * v.npars)
    assert v.bic(x) == pytest.approx(-2 * v.loglik(x) + np.log(500) * v.npars)


def test_family_choice_follows_the_criterion(u):
    """With a fixed structure, the first tree's inputs do not depend on the family choices, so
    each edge of the mixed fit must be the AIC winner among the two single-family fits."""
    M = av.Vinecop.from_data(u, controls()).matrix
    mix = av.Vinecop.from_data(u, controls(family_set=("atoms8", "sink4")), matrix=M)
    a = av.Vinecop.from_data(u, controls(selection_criterion="loglik"), matrix=M)
    s = av.Vinecop.from_data(
        u, controls(selection_criterion="loglik", family_set=("sink4",)), matrix=M
    )
    n = u.shape[0]
    edges = zip(mix._v.trees[0], a._v.trees[0], s._v.trees[0], strict=True)
    for k, (em, ea, es) in enumerate(edges):
        aic_a = -2 * n * ea.mean_loglik + 2 * ea.edf
        aic_s = -2 * n * es.mean_loglik + 2 * es.edf
        if min(aic_a, aic_s) >= 0:
            assert em.is_independence, k
        elif aic_s < aic_a:
            assert em.family == 1, k
        else:
            assert em.family == 0 and not em.is_independence, k
    full = av.Vinecop.from_data(
        u, controls(family_set=("atoms8", "sink4"), selection_criterion="loglik"), matrix=M
    )
    assert "indep" not in sum(full.families, [])


def test_logpdf_matches_edges(mixed, u):
    """The vine density is the product of the edge densities at the propagated h-values."""
    x = u[:300]
    lp = mixed.logpdf(x)
    W = mixed.rosenblatt(x)  # exercises every edge's h-function too
    assert np.all(np.isfinite(lp)) and np.all(np.isfinite(W))
    np.testing.assert_allclose(mixed.pdf(x), np.exp(lp))
    assert mixed.loglik(x) == pytest.approx(lp.sum())
    # tree 1 contributes c(u_a, u_b) of each edge directly
    tree1 = 0.0
    for e in range(D - 1):
        M = mixed.matrix
        a, b = M[D - 1 - e, e] - 1, M[0, e] - 1
        tree1 = tree1 + mixed.get_pair_copula(0, e).logpdf(np.column_stack([x[:, a], x[:, b]]))
    v1 = av.Vinecop.from_dict(mixed.to_dict() | {"trunc_lvl": 1})
    np.testing.assert_allclose(v1.logpdf(x), tree1, rtol=1e-12, atol=1e-12)


def test_rosenblatt_roundtrip(mixed):
    w = np.random.default_rng(2).random((2000, D))
    np.testing.assert_allclose(mixed.rosenblatt(mixed.inverse_rosenblatt(w)), w, atol=1e-8)


def test_rosenblatt_gives_independent_uniforms(mixed):
    s = mixed.simulate(20_000, seeds=[5])
    W = mixed.rosenblatt(s)
    for j in range(D):
        assert stats.kstest(W[:, j], "uniform").pvalue > 1e-3
    C = np.corrcoef(stats.norm.ppf(np.clip(W, 1e-12, 1 - 1e-12)).T)
    assert np.max(np.abs(C - np.eye(D))) < 0.03


def test_simulate_is_seeded_and_uniform(mixed):
    a = mixed.simulate(5000, seeds=[1, 2])
    np.testing.assert_array_equal(a, mixed.simulate(5000, seeds=[1, 2]))
    np.testing.assert_array_equal(a, mixed.sample(5000, seeds=[1, 2]))
    assert not np.array_equal(a, mixed.simulate(5000, seeds=[3]))
    for j in range(D):
        assert stats.kstest(a[:, j], "uniform").pvalue > 1e-3


def test_simulate_refit_recovers_loglik(mixed):
    """Refitting the structure to simulated data recovers the true held-out log-likelihood."""
    train = av.to_pseudo_obs(mixed.simulate(20_000, seeds=[11]))
    test = mixed.simulate(50_000, seeds=[12])
    refit = av.Vinecop.from_data(
        train, controls(family_set=("atoms8", "sink4")), matrix=mixed.matrix
    )
    true_ll = np.mean(mixed.logpdf(test))
    gap = true_ll - np.mean(refit.logpdf(test))
    assert true_ll > 0.5
    assert -0.005 < gap < 0.03, gap


def test_json_roundtrip_is_bit_exact(mixed, u):
    d = mixed.to_dict()
    assert d["format"] == "atomvine.Vinecop/2"
    s = json.dumps(d)
    v = av.Vinecop.from_dict(json.loads(s))
    assert v.to_dict() == d
    assert json.dumps(v.to_dict()) == s
    x = u[:1000]
    np.testing.assert_array_equal(v.logpdf(x), mixed.logpdf(x))
    np.testing.assert_array_equal(v.rosenblatt(x), mixed.rosenblatt(x))
    np.testing.assert_array_equal(v.simulate(500, seeds=[4]), mixed.simulate(500, seeds=[4]))
    np.testing.assert_array_equal(v.matrix, mixed.matrix)
    assert v.npars == mixed.npars and v.families == mixed.families


def test_fresh_fit_roundtrip_keeps_fit_summary(u):
    v = av.Vinecop.from_data(u, controls(family_set=("atoms8", "sink4")))
    w = av.Vinecop.from_dict(json.loads(json.dumps(v.to_dict())))
    assert w.to_dict() == v.to_dict()
    assert w.npars == v.npars
    assert w.fit_stats["train_mean_loglik"] == pytest.approx(v.fit_stats["train_mean_loglik"])
    for t in range(D - 1):
        for e in range(D - 1 - t):
            if v.get_family(t, e) == "sink4":
                assert w.get_pair_copula(t, e).penalty == v.get_pair_copula(t, e).penalty
            if v.get_family(t, e) == "atoms8":
                assert w.get_pair_copula(t, e).edf == pytest.approx(v.get_pair_copula(t, e).edf), (
                    t,
                    e,
                )


def test_old_format_still_loads():
    """A dictionary written by atomvine 0.1/0.2 (format 1) loads and evaluates identically."""
    fx = json.loads((DATA / "vinecop_v1.json").read_text())
    v = av.Vinecop.from_dict(fx["vine"])
    # The stored values were computed on Windows/MSVC; libm differs slightly across platforms.
    np.testing.assert_allclose(v.logpdf(np.array(fx["probe"])), fx["logpdf"], rtol=1e-9)
    assert v.to_dict() == fx["vine"]
    assert set(sum(v.families, [])) <= {"atoms8", "indep"}


def test_bad_dictionaries(mixed):
    d = mixed.to_dict()
    with pytest.raises(ValueError, match="format"):
        av.Vinecop.from_dict(d | {"format": "atomvine.Vinecop/3"})
    bad = json.loads(json.dumps(d))
    bad["trees"][0][0]["family"] = "tll"
    with pytest.raises(ValueError, match="family"):
        av.Vinecop.from_dict(bad)
    # format 1 cannot hold sink4 edges: the family key is not read there
    v1 = json.loads(json.dumps(d)) | {"format": "atomvine.Vinecop/1"}
    with pytest.raises(ValueError):
        av.Vinecop.from_dict(v1)


def test_threads_do_not_change_result(u):
    x = u[:1500]
    dicts = [
        av.Vinecop.from_data(
            x, av.FitControlsVinecop(family_set=("atoms8", "sink4"), num_threads=t)
        ).to_dict()
        for t in (1, 3, 0)
    ]
    assert dicts[0] == dicts[1] == dicts[2]


def test_fixed_structure(u):
    sel = av.Vinecop.from_data(u, controls(family_set=("sink4",)))
    M = np.array([[2, 3, 4, 4], [3, 4, 3, 0], [4, 2, 0, 0], [1, 0, 0, 0]])  # a D-vine
    v = av.Vinecop.from_data(u, controls(family_set=("sink4",)), matrix=M)

    def edge_sets(vine):
        return {
            (frozenset(e["conditioned"]), frozenset(e["conditioning"]))
            for tree in vine._edges
            for e in tree
        }

    want = {
        (frozenset({M[3 - e, e] - 1, M[t, e] - 1}), frozenset((M[:t, e] - 1).tolist()))
        for e in range(3)
        for t in range(3 - e)
    }
    assert edge_sets(v) == want
    again = av.Vinecop.from_data(u, controls(family_set=("sink4",)), matrix=sel.matrix)
    assert again.to_dict() == sel.to_dict()
    # a truncated fit of the same structure
    tr = av.Vinecop.from_data(u, controls(trunc_lvl=1), matrix=M)
    assert tr.trunc_lvl == 1 and edge_sets(tr) == want


@pytest.mark.parametrize(
    "M, msg",
    [
        (np.zeros((4, 4)), "anti-diagonal"),
        (np.array([[2, 3, 4, 4], [3, 4, 3, 0], [4, 2, 0, 0], [1, 0, 0, 0]])[:3, :3], "matrix"),
        (np.array([[2, 2, 4, 4], [3, 4, 3, 0], [4, 2, 0, 0], [1, 0, 0, 0]]), "repeats"),
        (np.array([[2, 4, 4, 4], [3, 3, 3, 0], [4, 2, 0, 0], [1, 0, 0, 0]]), "R-vine"),
        (np.array([[2, 3, 4, 4], [3, 4, 3, 0], [4, 2, 0, 0], [1, 0, 0, 0]]) + 0.5, "integers"),
        (np.array([[2, 3, 4, 4], [3, 4, 3, 0], [4, 2, 0, 0], [1, 9, 0, 0]]), "anti-diagonal"),
    ],
)
def test_rejects_bad_matrix(u, M, msg):
    with pytest.raises(ValueError, match=msg):
        av.Vinecop.from_data(u, controls(), matrix=M)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -0.1, 1.5])
def test_rejects_bad_input(mixed, u, bad):
    x = u[:200].copy()
    x[7, 2] = bad
    with pytest.raises(ValueError):
        av.Vinecop.from_data(x, controls(family_set=("atoms8", "sink4")))
    with pytest.raises(ValueError):
        mixed.logpdf(x)
    with pytest.raises(ValueError):
        mixed.rosenblatt(x)
    with pytest.raises(ValueError):
        mixed.inverse_rosenblatt(x)


def test_controls_validation():
    for fs in [(), ("tll",), ("atoms8", "indep"), "gaussian"]:
        with pytest.raises(ValueError, match="family_set"):
            av.FitControlsVinecop(family_set=fs)._to_core_vine()
    with pytest.raises(ValueError, match="sink4_controls"):
        av.FitControlsVinecop(sink4_controls=FitControlsSink4())._to_core_vine()
    c = av.FitControlsVinecop(
        family_set="sink4", sink4_controls=FitControlsSink4(auto=False, lam=1.0, q=3.0)
    )._to_core_vine()
    assert (c.family_atoms8, c.family_sink4) == (False, True)
    assert (c.sink4.automatic, c.sink4.lam, c.sink4.q) == (False, 1.0, 3.0)


def test_fixed_sink4_penalty(u):
    v = av.Vinecop.from_data(
        u[:1000],
        controls(
            family_set=("sink4",), sink4_controls=FitControlsSink4(auto=False, lam=0.3, q=2.0)
        ),
    )
    pens = {
        v.get_pair_copula(t, e).penalty
        for t in range(D - 1)
        for e in range(D - 1 - t)
        if v.get_family(t, e) == "sink4"
    }
    assert pens == {(0.3, 2.0)}


def test_experimental_warning(u):
    import atomvine.experimental._sink4 as s4

    s4._warned = False
    with pytest.warns(ExperimentalWarning):
        av.FitControlsVinecop(family_set=("sink4",))._to_core_vine()


def test_swapped_pair_copula_view(mixed, u):
    x = np.ascontiguousarray(u[:200, :2])
    for t in range(D - 1):
        for e in range(D - 1 - t):
            pc = mixed.get_pair_copula(t, e)
            if mixed.get_family(t, e) != "sink4":
                continue
            assert isinstance(pc, Sink4Bicop)
            inner = pc._inner if hasattr(pc, "_inner") else pc
            sw = x[:, ::-1] if inner is not pc else x
            np.testing.assert_array_equal(pc.logpdf(x), inner.logpdf(np.ascontiguousarray(sw)))
            np.testing.assert_allclose(
                pc.hinv1(np.column_stack([x[:, 0], pc.hfunc1(x)])), x[:, 1], atol=1e-9
            )


def test_to_pyvinecopulib_with_sink4(mixed):
    pv = pytest.importorskip("pyvinecopulib")
    conv = av.to_pyvinecopulib(mixed)
    assert isinstance(conv, pv.Vinecop)
    x = mixed.simulate(2000, seeds=[9])
    # the 30 x 30 tll grid is coarse; the log-likelihoods still agree to a few percent
    assert np.mean(np.log(conv.pdf(x))) == pytest.approx(np.mean(mixed.logpdf(x)), rel=0.1)


def test_fixed_matrix_is_preserved():
    """from_data(matrix=M) keeps the requested R-vine matrix, not just equivalent edges."""
    rng = np.random.default_rng(13)
    u5 = av.to_pseudo_obs(rng.standard_normal((1200, 5)).cumsum(axis=1))
    M = np.array(
        [
            [2, 2, 4, 4, 4],
            [4, 4, 2, 2, 0],
            [3, 3, 3, 0, 0],
            [1, 1, 0, 0, 0],
            [5, 0, 0, 0, 0],
        ]
    )
    for fams in [("atoms8",), ("sink4",), ("atoms8", "sink4")]:
        for trunc in (None, 2):
            ctl = av.FitControlsVinecop(
                family_set=fams, trunc_lvl=trunc, num_threads=2, selection_criterion="aic"
            )
            v = av.Vinecop.from_data(u5, ctl, matrix=M)
            np.testing.assert_array_equal(v.matrix, M)
            assert v.trunc_lvl == (4 if trunc is None else trunc)
            # The edge in matrix order is the edge requested by that column.
            for t in range(v.trunc_lvl):
                for e in range(5 - 1 - t):
                    edge = v._edges[t][e]["core"]
                    a = int(M[4 - e, e]) - 1
                    b = int(M[t, e]) - 1
                    cond = {int(x) - 1 for x in M[:t, e]}
                    assert {edge.var_a, edge.var_b} == {a, b}
                    assert set(edge.conditioning) == cond
            v2 = av.Vinecop.from_dict(json.loads(json.dumps(v.to_dict())))
            np.testing.assert_array_equal(v2.matrix, M)
            assert v2.to_dict() == v.to_dict()


def test_sink4_vine_edge_matches_direct_fit(u):
    """The vine's rank binning produces the same sink4 edge as fitting its columns directly."""
    v = av.Vinecop.from_data(
        u,
        controls(family_set=("sink4",), selection_criterion="loglik"),
        matrix=av.Vinecop.from_data(u, controls()).matrix,
    )
    tree1 = [e["core"] for e in v._edges[0] if e["core"].family == _core_sink4()]
    assert tree1
    for core in tree1:
        direct = Sink4Bicop.from_data(u[:, [core.var_a, core.var_b]])
        np.testing.assert_array_equal(np.asarray(core.sink4.parameters), direct.parameters)
        assert core.sink4.edf == direct.edf
        assert core.sink4_edf == direct.edf


def _core_sink4():
    from atomvine._vinecop import _SINK4

    return _SINK4


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda d: d.pop("dim"), "missing"),
        (lambda d: d.update(dim=9), "dimensional"),
        (lambda d: d.update(trunc_lvl=9), "trunc_lvl"),
        (lambda d: d["trees"].pop(), "trees"),
        (lambda d: d["trees"][1][0].update(s=99), "structure"),
        (lambda d: d["trees"][1][0].update(conditioning=[]), "structure"),
        (lambda d: d["trees"][0][0].pop("family", None), "family"),
        (lambda d: d["trees"][0][0].update(family="tll"), "family"),
        (lambda d: d["trees"][0][0].update(pair_copula=[]), "pair_copula"),
    ],
)
def test_malformed_v2_dictionaries(mixed, mutate, msg):
    d = mixed.to_dict()
    mutate(d)
    with pytest.raises(ValueError, match=msg):
        av.Vinecop.from_dict(d)


def test_malformed_sink4_edge_fields(mixed):
    def sink4_edge(d):
        return next(e for tree in d["trees"] for e in tree if e["family"] == "sink4")

    d = mixed.to_dict()
    e = sink4_edge(d)
    e.pop("edf")
    with pytest.raises(ValueError, match="edf"):
        av.Vinecop.from_dict(d)

    d = mixed.to_dict()
    sink4_edge(d)["edf"] = -1.0
    with pytest.raises(ValueError, match="edf"):
        av.Vinecop.from_dict(d)

    d = mixed.to_dict()
    sink4_edge(d)["pair_copula"]["scaling"] = [[1.0] * 61]
    with pytest.raises(ValueError, match="scaling"):
        av.Vinecop.from_dict(d)

    d = mixed.to_dict()
    e = next(e for tree in d["trees"] for e in tree if e["family"] == "atoms8")
    e.pop("mean_loglik", None)
    e["edf"] = 0.0
    with pytest.raises(ValueError, match="together"):
        av.Vinecop.from_dict(d)


def test_logpdf_num_threads_do_not_change_result(mixed, u):
    x = u[:1500]
    one = mixed.logpdf(x, num_threads=1)
    many = mixed.logpdf(x, num_threads=4)
    np.testing.assert_array_equal(one, many)


def test_simulate_empty_and_trunc_lvl_zero(u):
    v = av.Vinecop.from_data(u, controls(family_set=("sink4",), trunc_lvl=0))
    assert v.trunc_lvl == 0 and v.npars == 0
    np.testing.assert_allclose(v.logpdf(u[:20]), 0.0)
    np.testing.assert_allclose(v.rosenblatt(u[:20]), u[:20])
    s = v.simulate(0, seeds=[1])
    assert s.shape == (0, D)
    w = v.inverse_rosenblatt(v.simulate(50, seeds=[2]))
    assert w.shape == (50, D)
