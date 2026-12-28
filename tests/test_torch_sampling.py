"""atomvine.torch.VineSampler against the CPU core."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import atomvine as av  # noqa: E402
from atomvine.torch import VineSampler  # noqa: E402
from atomvine.torch._sampling import _schedule  # noqa: E402

CUDA = torch.cuda.is_available()


def _data(n, d, seed):
    from scipy import stats

    rng = np.random.default_rng(seed)
    R = np.full((d, d), 0.5) + 0.5 * np.eye(d)
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(R).T
    return av.to_pseudo_obs(stats.t.cdf(z * np.sqrt(4 / rng.chisquare(4, (n, 1))), 4))


@pytest.fixture(scope="module", params=[(2, None), (5, None), (5, 2)], ids=str)
def vine(request):
    d, trunc = request.param
    ctl = av.FitControlsVinecop(num_threads=2, trunc_lvl=trunc)
    return av.Vinecop.from_data(_data(1500, d, d), controls=ctl)


BACKENDS = [("cpu", "torch")] + ([("cuda", "torch"), ("cuda", "triton")] if CUDA else [])


@pytest.mark.parametrize(("device", "backend"), BACKENDS)
def test_matches_cpu_core(vine, device, backend):
    w = np.random.default_rng(1).random((3000, vine.dim))
    s = VineSampler(vine, device=device, backend=backend)
    x = vine.inverse_rosenblatt(w)
    np.testing.assert_allclose(s.inverse_rosenblatt(w).cpu().numpy(), x, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        s.rosenblatt(x).cpu().numpy(), vine.rosenblatt(x), rtol=0, atol=1e-10
    )


@pytest.mark.parametrize(("device", "backend"), BACKENDS)
def test_float32(vine, device, backend):
    w = np.random.default_rng(2).random((3000, vine.dim))
    s = VineSampler(vine, device=device, backend=backend, dtype=torch.float32)
    x = s.inverse_rosenblatt(w)
    assert x.dtype == torch.float32
    err = np.abs(x.cpu().numpy() - vine.inverse_rosenblatt(w))
    assert np.median(err) < 1e-5


def test_batch_of_vines(vine):
    """Same structure, different parameters: each slice uses its own vine."""
    d = vine.to_dict()
    rng = np.random.default_rng(3)
    vines = [vine]
    for _ in range(2):
        dd = {**d, "trees": [[dict(e) for e in t] for t in d["trees"]]}
        for t in dd["trees"]:
            for e in t:
                pc = e["pair_copula"]
                if any(pc["parameters"]):
                    th = np.asarray(pc["parameters"]) * (1 + 0.1 * rng.standard_normal(52))
                    e["pair_copula"] = av.Bicop(th).to_dict()
        vines.append(av.Vinecop.from_dict(dd))
    dev = "cuda" if CUDA else "cpu"
    s = VineSampler(vines, device=dev)
    w = rng.random((3, 500, vine.dim))
    x = s.inverse_rosenblatt(w).cpu().numpy()
    for k, v in enumerate(vines):
        np.testing.assert_allclose(x[k], v.inverse_rosenblatt(w[k]), rtol=0, atol=1e-10)
    assert s.simulate(100).shape == (3, 100, vine.dim)


def test_batch_rejects_different_structures(vine):
    bigger = av.Vinecop.from_data(_data(500, vine.dim + 1, 99))
    with pytest.raises(ValueError):
        VineSampler([vine, bigger], device="cpu")
    other = av.Vinecop.from_data(_data(500, vine.dim, 99)[:, ::-1].copy())
    if not np.array_equal(other.matrix, vine.matrix):
        with pytest.raises(ValueError):
            VineSampler([vine, other], device="cpu")


def test_schedule_levels_respect_dependencies(vine):
    from atomvine._vinecop import _Sampler

    steps, out = _Sampler(vine).program(True)
    S = _schedule(vine.dim, steps, out)
    assert sum(len(e) + len(i) for e, i in S.levels) == len(steps)
    written: set = set(range(vine.dim))
    for ev, iv in S.levels:
        reads = {int(x) for x in ev[:, 1:3].ravel()} | {int(x) for x in iv[:, 1:3].ravel()}
        assert reads <= written
        outs = [int(x) for x in ev[:, 3]] + [int(x) for x in iv[:, 3]]
        assert len(set(outs)) == len(outs)
        assert not set(outs) & reads  # a level never overwrites what it reads
        written |= set(outs)


def test_simulate_shape_and_range(vine):
    s = VineSampler(vine, device="cpu")
    x = s.simulate(1000, generator=torch.Generator().manual_seed(0))
    assert x.shape == (1000, vine.dim)
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0


def test_rejects_non_uniform_inputs(vine):
    s = VineSampler(vine, device="cpu")
    good = np.full((2, vine.dim), 0.5)
    for bad, match in (
        (np.where(good > 0.4, np.nan, good), "NaN or infinite"),
        (np.where(good > 0.4, np.inf, good), "NaN or infinite"),
        (good - 0.6, r"\[0, 1\]"),
        (good + 0.6, r"\[0, 1\]"),
    ):
        with pytest.raises(ValueError, match=match):
            s.inverse_rosenblatt(bad)
        with pytest.raises(ValueError, match=match):
            s.rosenblatt(bad)


def test_rejects_sink4_vines():
    vine = av.Vinecop.from_data(
        _data(400, 2, 2),
        controls=av.FitControlsVinecop(family_set=("sink4",), num_threads=2),
    )
    with pytest.raises(ValueError, match="ATOMS8-only"):
        VineSampler(vine, device="cpu")
