"""Pure-NumPy checks for the GPU model constants (no PyTorch needed)."""

import math
import subprocess
import sys

import numpy as np
import pytest
from scipy.special import eval_hermitenorm
from scipy.stats import norm

import atomvine as av
from atomvine.gpu import _reference
from atomvine.gpu._model import (
    NG,
    P0,
    PF,
    Model,
    atom_values,
    default_model,
    hermite,
    norm_cdf,
    norm_quantile,
)
from atomvine.gpu._selection import _Node, enumerate_candidates, mst_kruskal
from atomvine.gpu._types import PairFitOptions


def test_norm_quantile_roundtrip():
    z = np.linspace(-3.5, 3.5, 4001)
    assert np.abs(norm_quantile(norm_cdf(z)) - z).max() < 1e-12
    assert np.abs(norm_quantile(norm.cdf(z)) - z).max() < 1e-12


def test_norm_quantile_tail():
    z = np.linspace(-6.0, 6.0, 4001)
    assert np.abs(norm_quantile(norm.cdf(z)) - z).max() < 1e-7


def test_hermite_matches_scipy():
    h = hermite(np.array([2.0]))[0]
    for k in range(9):
        want = eval_hermitenorm(k, 2.0) / math.sqrt(math.factorial(k))
        assert abs(h[k] - want) < 1e-12


def test_atom_values_are_finite():
    u = np.linspace(0.01, 0.99, 25)
    a = atom_values(u, u)
    assert a.shape == (25, 8)
    assert np.all(np.isfinite(a))


def test_model_shapes_and_normalisation():
    m = Model()
    assert m.Phi.shape == (NG, PF)
    assert m.ij.shape == m.ik.shape == (P0,)
    assert m.W.sum() == pytest.approx(1.0, abs=1e-6)
    assert m.gHg.shape[1] == 9
    assert m.gAtom.shape[-1] == 8


def test_default_model_is_cached_and_read_only():
    a = default_model()
    b = default_model()
    assert a is b
    with pytest.raises(ValueError):
        a.Phi[0, 0] = 1.0


def test_gpu_import_does_not_load_scipy_special():
    code = (
        "import sys\n"
        "import atomvine.gpu\n"
        "assert 'scipy.special' not in sys.modules, 'scipy.special imported eagerly'\n"
        "assert 'scipy' not in sys.modules, 'scipy imported eagerly'\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_pair_fit_options_validate():
    with pytest.raises(ValueError):
        PairFitOptions(max_iter=0)
    with pytest.raises(ValueError):
        PairFitOptions(grad_tol=0.0)
    with pytest.raises(ValueError):
        PairFitOptions(penalty=-1.0)


def test_mst_kruskal_prefers_high_weights():
    pairs = np.array([[0, 1], [1, 2], [0, 2]])
    assert mst_kruskal(np.array([1.0, 3.0, 2.0]), pairs, 3) == [1, 2]
    # Stable tie-break: lower candidate indices win.
    assert mst_kruskal(np.array([1.0, 1.0, 1.0]), pairs, 3) == [0, 1]


def test_enumerate_candidates_uses_proximity_condition():
    nodes = [
        _Node((0, 1), frozenset({0, 1})),
        _Node((0, 2), frozenset({0, 2})),
        _Node((2, 3), frozenset({2, 3})),
    ]
    assert enumerate_candidates(nodes) == [(0, 1, 0), (1, 2, 2)]


def test_reference_pair_fit_matches_cpu():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 3)).cumsum(axis=1)
    u = av.to_pseudo_obs(x)
    mhat = _reference.statistics(u, 0, 1)
    ref = _reference.fit(mhat, u.shape[0])
    cpu = av.Bicop.from_data(u[:, [0, 1]])
    # Platform tolerance: the aarch64 wheel measured 1.1e-5 parameter drift and
    # 1.8e-5 log-normaliser drift between the NumPy reference and the C++ fit.
    assert np.max(np.abs(ref.parameters - cpu.parameters)) < 5e-5
    assert abs(ref.log_normalizer - cpu.log_normalizer) < 5e-5
    assert abs(ref.mean_loglik - cpu.loglik(u[:, [0, 1]]) / u.shape[0]) < 5e-5
    # Iteration counts depend on SIMD/FMA rounding (aarch64 measured 6 vs 16), so only
    # require that both solvers converge in a reasonable number of steps.
    assert 0 < ref.iterations < 100
    assert 0 < cpu.fit_iterations < 100
