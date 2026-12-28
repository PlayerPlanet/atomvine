"""Tests for the benchmark-suite utilities (benchmarks/ suite v2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import dgp  # noqa: E402
import odd_shapes  # noqa: E402
import suite_v2  # noqa: E402


def test_dvine_matrix_is_valid_rvine_matrix():
    pytest.importorskip("pyvinecopulib")
    import pyvinecopulib as pv

    for d in (2, 4, 6):
        M = dgp.dvine_matrix(d)
        assert M.shape == (d, d)
        diag = [int(M[d - 1 - e, e]) for e in range(d)]
        assert sorted(diag) == list(range(1, d + 1))
        # Round-trips through pyvinecopulib's R-vine matrix reader.
        s = pv.RVineStructure.from_matrix(M.astype(np.uint64))
        assert s.dim == d


def test_dgp_exposes_matrices():
    dgp_ar = dgp.gaussian_ar1(5)
    np.testing.assert_array_equal(dgp_ar.matrix, dgp.dvine_matrix(5))
    dgp_mix = dgp.gaussian_mixture(5)
    np.testing.assert_array_equal(dgp_mix.matrix, dgp.dvine_matrix(5))
    pytest.importorskip("pyvinecopulib")
    dgp_pv = dgp.parametric_vine(5, seed=3)
    assert dgp_pv.matrix is not None and dgp_pv.matrix.shape == (5, 5)


def test_odd_shapes_includes_kdecopula_mixtures():
    names = [s.name for s in odd_shapes.PAPER_SHAPES]
    assert names == ["mixture-1", "mixture-2", "mixture-3"]
    assert all(s.source == "arXiv:1603.04229" for s in odd_shapes.PAPER_SHAPES)
    assert set(odd_shapes.SHAPE_SETS) == {"core", "paper", "all"}
    assert len(odd_shapes.SHAPE_SETS["all"]) == 9
    shape = odd_shapes.PAPER_SHAPES[0]
    u1, lc1 = shape.sample(500, 7)
    u2, lc2 = shape.sample(500, 7)
    assert u1.shape == (500, 2) and lc1.shape == (500,)
    np.testing.assert_array_equal(u1, u2)
    assert np.all(np.isfinite(lc1))
    assert np.all((u1 > 0) & (u1 < 1))


def test_tll_variants_and_grid_sizes():
    assert odd_shapes.TLL_VARIANTS["tll-constant"] == ("constant", 30)
    assert odd_shapes.TLL_VARIANTS["tll-quadratic"] == ("quadratic", 30)
    assert odd_shapes.TLL_VARIANTS["tll-quadratic-g15"] == ("quadratic", 15)
    assert odd_shapes.TLL_VARIANTS["tll-quadratic-g60"] == ("quadratic", 60)
    assert "tll-quadratic-g15" in odd_shapes.ALL_METHODS


def test_parametric_itau_families_are_at_most_two_parameter():
    pv = pytest.importorskip("pyvinecopulib")
    fams = odd_shapes.parametric_itau_families()
    assert pv.BicopFamily.tawn not in fams
    assert pv.BicopFamily.indep in fams
    assert all(pv.Bicop(family=f).npars <= 2 for f in fams)


def test_method_aliases_and_validation():
    assert suite_v2.pair_method_name("atoms8") == "atomvine"
    assert suite_v2.pair_method_name("atoms8-mle") == "atomvine-mle"
    assert suite_v2.pair_method_name("tll-quadratic-g15") == "tll-quadratic-g15"
    assert suite_v2.validate_methods(suite_v2.DEFAULT_METHODS, "shapes")
    assert suite_v2.validate_methods(suite_v2.DEFAULT_METHODS, "vine-fixed")
    with pytest.raises(ValueError):
        suite_v2.validate_methods(["not-a-method"], "vine-fixed")


def test_timed_returns_positive_summary():
    calls = []

    def f():
        calls.append(1)
        return 1

    out = suite_v2.timed(f, reps=3)
    assert len(calls) == 4  # warm-up + 3 repeats
    assert set(out) == {"median_s", "min_s", "mean_s", "std_s"}
    assert out["min_s"] >= 0 and out["median_s"] >= out["min_s"]


def test_jsonl_log_resume_and_meta(tmp_path):
    path = tmp_path / "log.jsonl"
    log = suite_v2.Log(path)
    log.write_meta({"machine": {"cpu": "test"}})
    log.write({"key": "a", "suite": "x", "value": 1}, echo=False)
    log.write({"key": "b", "suite": "x", "value": 2}, echo=False)

    resumed = suite_v2.Log(path)
    assert {"a", "b"} <= resumed.done
    resumed.write_meta({"machine": {"cpu": "other"}})  # meta is not duplicated
    resumed.write({"key": "c", "suite": "x", "value": 3}, echo=False)
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    assert sum(r.get("meta", False) for r in recs) == 1
    assert recs[0]["machine"]["cpu"] == "test"
    assert [r.get("key") for r in recs[1:]] == ["a", "b", "c"]

    fresh = suite_v2.Log(path, overwrite=True)
    assert not fresh.done and not fresh.has_meta and not path.exists()


def test_render_report_reads_all_suites(tmp_path):
    rows = [
        {"meta": True, "machine": {"cpu": "test", "cores": 1}},
        {
            "key": "s1",
            "suite": "shapes",
            "shape": "mixture-1",
            "n": 500,
            "seed": 0,
            "method": "atoms8",
            "kl": 0.1,
            "fit_s": 0.01,
        },
        {
            "key": "p1",
            "suite": "pair-eval",
            "case": "gaussian",
            "method": "atoms8",
            "operation": "pdf",
            "n": 500,
            "seed": 0,
            "eval_n": 1000,
            "eval_threads": 1,
            "reps": 1,
            "fit_s": 0.01,
            "median_s": 0.001,
        },
        {
            "key": "v1",
            "suite": "vine-fixed",
            "dgp": "gauss-ar1",
            "d": 5,
            "n": 1000,
            "seed": 0,
            "structure": "fixed",
            "method": "atoms8",
            "kl": 0.02,
            "fit_s": 0.1,
            "selection_criterion": "aic",
        },
        {
            "key": "e1",
            "suite": "vine-eval",
            "dgp": "gauss-ar1",
            "d": 5,
            "n": 1000,
            "seed": 0,
            "method": "atoms8",
            "operation": "pdf",
            "eval_n": 1000,
            "eval_threads": 1,
            "fit_s": 0.1,
            "median_s": 0.002,
        },
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "report.txt"
    text = suite_v2.render_report([str(path)], out=str(out), echo=False)
    assert out.read_text() == text
    assert "mixture-1" in text
    assert "Pair-level evaluation timings" in text
    assert "structure=fixed" in text
    assert "Vine-level evaluation timings" in text


def test_paper_run_machine_metadata_and_tll_variants():
    pytest.importorskip("pyvinecopulib")
    import importlib.util

    spec = importlib.util.spec_from_file_location("paper_run", BENCH / "run.py")
    paper_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper_run)
    meta = paper_run.machine("unit-test")
    assert meta["label"] == "unit-test"
    assert meta["pyvinecopulib"] == "1.0.1"
    assert meta["pyvinecopulib_file"]
    assert "loadavg_start" in meta and meta["loadavg_start"] is not None

    import tll_variants

    assert set(tll_variants.VARIANTS) == {
        "tll-constant",
        "tll-linear",
        "tll-quadratic",
        "tll-constant-g15",
        "tll-quadratic-g15",
        "tll-constant-g60",
        "tll-quadratic-g60",
    }
    assert tll_variants.VARIANTS["tll-linear"] == ("linear", 30)
    assert tll_variants.VARIANTS["tll-quadratic-g60"] == ("quadratic", 60)
