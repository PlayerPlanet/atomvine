import numpy as np
import pytest
from scipy import stats

import atomvine as av

pv = pytest.importorskip("pyvinecopulib")


def sample_vine(d, n, seed):
    s = pv.RVineStructure.sample(d, natural_order=False, seeds=[11])
    fams = [pv.BicopFamily.clayton, pv.BicopFamily.gumbel]
    pcs = [
        [
            pv.Bicop(
                family=fams[(t + e) % 2],
                rotation=[0, 90, 180, 270][(t + e) % 4],
                parameters=np.array([[1.5]]),
            )
            for e in range(d - 1 - t)
        ]
        for t in range(d - 1)
    ]
    truth = pv.Vinecop.from_structure(structure=s, pair_copulas=pcs)
    return truth.sample(n, seeds=[seed])


def test_matrix_accepted_by_pyvinecopulib():
    u = sample_vine(5, 5000, 1)
    v = av.Vinecop.from_data(u)
    s = pv.RVineStructure.from_matrix(v.matrix.astype(np.uint64))
    assert s.dim == 5


def test_converted_vine_matches_density():
    u = sample_vine(4, 10_000, 2)
    ut = sample_vine(4, 5000, 3)
    v = av.Vinecop.from_data(u)
    p = av.to_pyvinecopulib(v)
    assert p.dim == 4
    # The 30 x 30 tll grid approximates the ATOMS8 density; vine log-likelihoods stay close.
    assert abs(np.mean(v.logpdf(ut)) - p.loglik(ut) / len(ut)) < 0.1


def test_pair_copula_orientation():
    u = sample_vine(4, 10_000, 4)
    v = av.Vinecop.from_data(u)
    p = av.to_pyvinecopulib(v)
    x = np.array([[0.2, 0.7], [0.7, 0.2], [0.4, 0.45]])
    for t in range(3):
        for e in range(3 - t):
            np.testing.assert_allclose(
                v.get_pair_copula(t, e).pdf(x), p.get_pair_copula(t, e).pdf(x), rtol=0.05
            )


def test_truncated_conversion():
    u = sample_vine(5, 5000, 5)
    v = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(trunc_lvl=2))
    p = av.to_pyvinecopulib(v)
    assert p.trunc_lvl == 2


def test_bicop_conversion():
    z = np.random.default_rng(6).multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 5000)
    b = av.Bicop.from_data(av.to_pseudo_obs(z))
    pb = av.to_pyvinecopulib(b)
    x = stats.norm.cdf(
        np.random.default_rng(7).multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 2000)
    )
    assert abs(np.mean(b.logpdf(x)) - np.mean(np.log(pb.pdf(x)))) < 0.02
