"""GPU-selector tests.  Skipped when PyTorch is not installed."""

import os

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


@pytest.mark.parametrize("device", DEVICES)
def test_full_depth_matches_cpu(device):
    u = ar1(2000, 5, 0.6, seed=3)
    result = GpuSelector(
        device=device,
        chunk_pairs=64,
        compile=False,
        fit=PairFitOptions(max_iter=40),
    ).select(u)
    cpu = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(trunc_lvl=None, num_threads=2))

    assert len(result.trees) == 4
    assert result.n_fitted == 10
    for tree in range(4):
        assert edge_set(result, tree) == cpu_edge_set(cpu, tree)

    gpu_vine = result.to_vinecop()
    assert gpu_vine.trunc_lvl == 4
    np.testing.assert_allclose(gpu_vine.logpdf(u[:64]), cpu.logpdf(u[:64]), atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_independence_full_depth(device):
    rng = np.random.default_rng(0)
    n, d, dependent = 5000, 6, 4
    z = rng.standard_normal((n, d))
    x = np.empty_like(z)
    x[:, 0] = z[:, 0]
    for j in range(1, dependent):
        x[:, j] = 0.8 * x[:, j - 1] + np.sqrt(1.0 - 0.8**2) * z[:, j]
    x[:, dependent:] = rng.standard_normal((n, d - dependent))
    u = av.to_pseudo_obs(x)

    result = GpuSelector(device=device, chunk_pairs=32, compile=False, fallback="raise").select(u)
    assert not result.fallback
    cpu = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(trunc_lvl=None, num_threads=2))
    for tree in range(d - 1):
        assert edge_set(result, tree) == cpu_edge_set(cpu, tree)
        assert sum(e.independent for e in result.trees[tree]) == sum(
            e["core"].pair_copula.is_independence for e in cpu._edges[tree]
        )
    gpu_vine = result.to_vinecop()
    np.testing.assert_allclose(gpu_vine.logpdf(u[:64]), cpu.logpdf(u[:64]), atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_cpu_fallback_on_degenerate_structure(device):
    rng = np.random.default_rng(0)
    n, d, dependent = 5000, 6, 3
    z = rng.standard_normal((n, d))
    x = np.empty_like(z)
    x[:, 0] = z[:, 0]
    for j in range(1, dependent):
        x[:, j] = 0.8 * x[:, j - 1] + np.sqrt(1.0 - 0.8**2) * z[:, j]
    x[:, dependent:] = rng.standard_normal((n, d - dependent))
    u = av.to_pseudo_obs(x)

    with pytest.raises(RuntimeError):
        GpuSelector(device=device, chunk_pairs=32, compile=False, fallback="raise").select(u)

    with pytest.warns(RuntimeWarning, match="falling back to CPU"):
        result = GpuSelector(device=device, chunk_pairs=32, compile=False).select(u)
    assert result.fallback
    cpu = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(trunc_lvl=None, num_threads=2))
    for tree in range(d - 1):
        assert edge_set(result, tree) == cpu_edge_set(cpu, tree)


def test_selection_criterion_is_fixed():
    u = ar1(1000, 4, 0.5, seed=4)
    result = GpuSelector(
        device="cpu",
        chunk_pairs=32,
        compile=False,
        selection_criterion="loglik",
    ).select(u)
    assert result.selection_criterion == "loglik"
    assert not result.independent.any()
    with pytest.raises(ValueError):
        result.to_vinecop("aic")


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
    with pytest.raises(ValueError):
        GpuSelector(max_trees=0)
    with pytest.raises(ValueError):
        GpuSelector(stat_dtype="float16")
    with pytest.raises(ValueError):
        GpuSelector(fallback="gpu")
    with pytest.raises(ValueError):
        GpuSelector(chunk_pairs=0)
    with pytest.raises(ValueError):
        GpuSelector(device="cpu", compile=False).select(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        GpuSelector(device="cpu", compile=False).select(np.full((20, 2), 1.5))
    with pytest.raises(ValueError):
        GpuSelector(device="mps", compile=False).select(np.random.default_rng(0).random((20, 3)))
    if torch.cuda.is_available():
        from atomvine.gpu._torch import resolve_device

        assert resolve_device("cuda").type == "cuda"
        assert resolve_device(torch.device("cpu")).type == "cpu"
    else:
        with pytest.raises(RuntimeError, match="CUDA was requested"):
            GpuSelector(device="cuda", compile=False).select(
                np.random.default_rng(0).random((20, 3))
            )


def test_compile_is_opt_in():
    assert GpuSelector().compile is False


def test_torch_available():
    assert torch_available()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_fp32_fp64_tolerance():
    """CUDA selection matches the CPU reference within the documented tolerance."""
    u = ar1(1000, 8, 0.6, seed=5)
    cpu = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(trunc_lvl=None, num_threads=2))
    cpu_edges = {
        (frozenset(e["conditioned"]), tuple(sorted(e["conditioning"]))): e["core"].pair_copula
        for tree in cpu._edges
        for e in tree
    }
    for stat_dtype, param_tol in (("float32", 1e-3), ("float64", 5e-4)):
        result = GpuSelector(
            device="cuda", stat_dtype=stat_dtype, chunk_pairs=64, compile=False
        ).select(u)
        assert not result.fallback
        for tree in range(7):
            assert edge_set(result, tree) == cpu_edge_set(cpu, tree)
        for edge in result.edges:
            if not edge.fitted or edge.independent:
                continue
            key = (frozenset((edge.var_a, edge.var_b)), tuple(sorted(edge.conditioning)))
            pc = cpu_edges[key]
            assert np.max(np.abs(edge.parameters - pc.parameters)) < param_tol
            assert abs(edge.log_normalizer - pc.log_normalizer) < 1e-4
            assert abs(edge.mean_loglik - pc.mean_loglik) < 1e-5
        np.testing.assert_allclose(
            result.to_vinecop().logpdf(u[:64]), cpu.logpdf(u[:64]), atol=5e-3
        )


@pytest.mark.skipif(
    os.environ.get("ATOMVINE_TEST_COMPILE") != "1",
    reason="set ATOMVINE_TEST_COMPILE=1 to run the slow torch.compile check",
)
@pytest.mark.parametrize("device", DEVICES)
def test_compiled_atom_kernel_matches_eager(device):
    u = ar1(500, 4, 0.6, seed=8)
    eager = GpuSelector(device=device, chunk_pairs=16, compile=False, fallback="raise").select(u)
    compiled = GpuSelector(device=device, chunk_pairs=16, compile=True, fallback="raise").select(u)
    for tree in range(3):
        assert edge_set(compiled, tree) == edge_set(eager, tree)
    np.testing.assert_allclose(compiled.parameters, eager.parameters, atol=1e-3)
    np.testing.assert_allclose(
        compiled.to_vinecop().logpdf(u[:32]), eager.to_vinecop().logpdf(u[:32]), atol=5e-3
    )
