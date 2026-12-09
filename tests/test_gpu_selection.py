"""GPU-selector tests.  Skipped when PyTorch is not installed."""

import numpy as np
import pytest

import atomvine as av
from atomvine.gpu import GpuSelector, PairFitOptions, select_two_trees, torch_available

torch = pytest.importorskip("torch")

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def ar1(n, d, rho, seed):
    rng = np.random.default_rng(seed)
    z = np.empty((n, d))
    z[:, 0] = rng.standard_normal(n)
    for j in range(1, d):
        z[:, j] = rho * z[:, j - 1] + np.sqrt(1.0 - rho**2) * rng.standard_normal(n)
    return av.to_pseudo_obs(z)


def gpu_key(edge):
    return frozenset((edge.var_a, edge.var_b)), edge.conditioning


def cpu_key(edge):
    return frozenset(edge["conditioned"]), tuple(sorted(edge["conditioning"]))


def edge_set(result, tree):
    return {gpu_key(e) for e in result.trees[tree]}


def cpu_edge_set(vine, tree):
    return {cpu_key(e) for e in vine._edges[tree]}


@pytest.mark.parametrize("device", DEVICES)
def test_two_trees_match_cpu(device):
    u = ar1(2000, 5, 0.6, seed=0)
    result = GpuSelector(
        device=device,
        chunk_pairs=64,
        compile=False,
        max_trees=2,
        fit=PairFitOptions(max_iter=30),
    ).select(u)
    cpu = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(trunc_lvl=2, num_threads=2))

    assert result.dim == 5
    assert len(result.trees) == 4
    assert edge_set(result, 0) == cpu_edge_set(cpu, 0)
    assert edge_set(result, 1) == cpu_edge_set(cpu, 1)
    assert result.n_fitted == 7

    gpu_vine = result.to_vinecop()
    assert gpu_vine.trunc_lvl == 2
    np.testing.assert_allclose(gpu_vine.logpdf(u[:64]), cpu.logpdf(u[:64]), atol=5e-3)
    assert gpu_vine.matrix.shape == (5, 5)


def test_one_tree_and_completion():
    u = ar1(1000, 4, 0.5, seed=1)
    result = GpuSelector(device="cpu", chunk_pairs=32, compile=False, max_trees=1).select(u)
    cpu = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(trunc_lvl=1, num_threads=2))
    assert edge_set(result, 0) == cpu_edge_set(cpu, 0)
    assert result.n_fitted == 3
    gpu_vine = result.to_vinecop()
    assert gpu_vine.trunc_lvl == 1
    np.testing.assert_allclose(gpu_vine.logpdf(u[:64]), cpu.logpdf(u[:64]), atol=5e-3)


def test_two_dimensions_has_one_tree():
    u = ar1(500, 2, 0.4, seed=2)
    result = select_two_trees(u, device="cpu", chunk_pairs=16, compile=False)
    assert len(result.trees) == 1
    assert result.n_fitted == 1
    assert result.to_vinecop().matrix.shape == (2, 2)


def test_validation():
    with pytest.raises(NotImplementedError):
        GpuSelector(max_trees=3)
    with pytest.raises(ValueError):
        GpuSelector(stat_dtype="float16")
    with pytest.raises(ValueError):
        GpuSelector(chunk_pairs=0)
    with pytest.raises(ValueError):
        GpuSelector(device="cpu", compile=False).select(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        GpuSelector(device="cpu", compile=False).select(np.full((20, 2), 1.5))
    with pytest.raises(ValueError):
        GpuSelector(device="mps", compile=False).select(np.random.default_rng(0).random((20, 3)))


def test_compile_is_opt_in():
    assert GpuSelector().compile is False


def test_torch_available():
    assert torch_available()
