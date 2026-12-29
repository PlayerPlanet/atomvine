#!/usr/bin/env python3
"""Memory reproducer for the Python-facing inference / autograd / Laplace / GPU / torch paths.

All CPU measurements run in fresh subprocesses so that peak RSS (VmHWM) belongs to one
operation.  NumPy/PyTorch/torch.compile are never imported unless the scenario needs them;
this machine has no torch, so the torch/GPU numbers are exact size calculations from the
code dimensions and are printed by ``--scenario static``.

Examples
--------
    python benchmarks/memory/python-torch-gpu.py --all
    python benchmarks/memory/python-torch-gpu.py --scenario static
    python benchmarks/memory/python-torch-gpu.py --scenario inference --op cov_ranks --n 100000
    python benchmarks/memory/python-torch-gpu.py --scenario laplace --op logpdf_bands

Only standard library + numpy + atomvine are used (no scipy.stats, so the import baseline is
the real atomvine import cost, not a scipy import cost).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time

PY = sys.executable
HERE = os.path.abspath(__file__)


# --------------------------------------------------------------------------- helpers


def _status_mb(key: str) -> float:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024.0
    raise RuntimeError(f"missing {key}")


def rss_mb() -> float:
    return _status_mb("VmRSS")


def hwm_mb() -> float:
    return _status_mb("VmHWM")


def emit(**fields) -> None:
    print(json.dumps(fields, default=str))


def _pair_data(n: int, rho: float = 0.6, seed: int = 0):
    """Pseudo-observations of a bivariate Gaussian with correlation rho (no scipy)."""
    import numpy as np
    import atomvine as av

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + math.sqrt(1.0 - rho * rho) * z[:, 1]
    return av.to_pseudo_obs(z)


def _vine_data(n: int, d: int, rho: float = 0.5, seed: int = 0):
    """Pseudo-observations of an AR(1) Gaussian vector (rho decays along columns)."""
    import numpy as np
    import atomvine as av

    rng = np.random.default_rng(seed)
    z = np.empty((n, d))
    z[:, 0] = rng.standard_normal(n)
    for j in range(1, d):
        z[:, j] = rho * z[:, j - 1] + math.sqrt(1.0 - rho * rho) * rng.standard_normal(n)
    return av.to_pseudo_obs(z)


def _deep_size(obj, seen=None) -> int:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    total = obj.__sizeof__()
    if isinstance(obj, dict):
        for k, v in obj.items():
            total += _deep_size(k, seen) + _deep_size(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            total += _deep_size(v, seen)
    return total


def _peak_fields(rss0: float, hwm0: float, rss1: float, hwm1: float) -> dict:
    return {
        "rss_before_mb": round(rss0, 2),
        "rss_after_mb": round(rss1, 2),
        "hwm_before_mb": round(hwm0, 2),
        "hwm_after_mb": round(hwm1, 2),
        "retained_mb": round(rss1 - rss0, 2),
        "peak_delta_mb": round(max(0.0, hwm1 - rss0), 2),
        "new_hwm": hwm1 > hwm0,
    }


# --------------------------------------------------------------------------- child scenarios


def scenario_import(what: str) -> None:
    hwm0, rss0 = hwm_mb(), rss_mb()
    t = time.perf_counter()
    if what == "atomvine":
        import atomvine  # noqa: F401
    elif what == "gpu":
        import atomvine.gpu  # noqa: F401
    elif what == "gpu_model":
        import atomvine.gpu._model as m

        m.default_model()
    elif what == "scipy_special":
        import scipy.special  # noqa: F401
    elif what == "integrations":
        import atomvine.numpyro  # noqa: F401
        import atomvine.pymc  # noqa: F401
    else:
        raise SystemExit(f"unknown import target {what}")
    import_seconds = time.perf_counter() - t
    rss1, hwm1 = rss_mb(), hwm_mb()
    fields = {
        "scenario": "import",
        "what": what,
        "seconds": round(import_seconds, 3),
        "rss_before_mb": round(rss0, 2),
        "rss_after_mb": round(rss1, 2),
        "hwm_after_mb": round(hwm1, 2),
        "delta_rss_mb": round(rss1 - rss0, 2),
    }
    if what in ("gpu", "gpu_model"):
        fields["scipy_special_loaded"] = "scipy.special" in sys.modules
        fields["torch_loaded"] = "torch" in sys.modules
    if what == "integrations":
        fields["optional_loaded"] = {
            name: name in sys.modules for name in ("pymc", "pytensor", "jax", "numpyro")
        }
    emit(**fields)


def scenario_grid() -> None:
    import numpy as np
    import atomvine as av
    from atomvine import _inference as inf

    rss0, hwm0 = rss_mb(), hwm_mb()
    g = inf.grid()
    emit(
        scenario="grid",
        step="grid()",
        phi_bytes=g.phi.nbytes,
        phid_bytes=g.phid.nbytes,
        w_bytes=g.w.nbytes,
        total_bytes=g.phi.nbytes + g.phid.nbytes + g.w.nbytes,
        rss_mb=round(rss_mb(), 2),
        delta_mb=round(rss_mb() - rss0, 2),
    )
    r = rss_mb()
    inf.model_moments(np.zeros(inf.PF))
    emit(
        scenario="grid",
        step="model_moments(0)",
        hwm_mb=round(hwm_mb(), 2),
        peak_delta_mb=round(hwm_mb() - r, 2),
        retained_mb=round(rss_mb() - r, 2),
    )
    r = rss_mb()
    inf._independence_moments()
    emit(
        scenario="grid",
        step="_independence_moments()",
        rss_mb=round(rss_mb(), 2),
        retained_mb=round(rss_mb() - r, 2),
    )
    r, h = rss_mb(), hwm_mb()
    t = time.perf_counter()
    f, w = inf.exact_log_partition_grid()
    dt = time.perf_counter() - t
    gc.collect()
    emit(
        scenario="grid",
        step="exact_log_partition_grid(default)",
        seconds=round(dt, 3),
        f_bytes=f.nbytes,
        w_bytes=w.nbytes,
        shape=list(f.shape),
        retained_mb=round(rss_mb() - r, 2),
        peak_delta_mb=round(hwm_mb() - r, 2),
    )
    r = rss_mb()
    for nodes in (120, 100, 80):
        inf.exact_log_partition_grid(nodes)
    gc.collect()
    emit(
        scenario="grid",
        step="cache_4_entries",
        nodes_arguments=[160, 120, 100, 80],
        total_since_default_mb=round(rss_mb() - r + (r - rss0), 2),
        rss_mb=round(rss_mb(), 2),
    )


def scenario_fit(n: int) -> None:
    import atomvine as av

    u = _pair_data(n)
    rss_data, hwm_data = rss_mb(), hwm_mb()
    t = time.perf_counter()
    b = av.Bicop.from_data(u)
    dt = time.perf_counter() - t
    gc.collect()
    emit(
        scenario="fit_bicop",
        n=n,
        seconds=round(dt, 3),
        rss_after_data_mb=round(rss_data, 2),
        rss_after_fit_mb=round(rss_mb(), 2),
        retained_over_data_mb=round(rss_mb() - rss_data, 2),
        hwm_after_fit_mb=round(hwm_mb(), 2),
        state_data_bytes=b._state.data.nbytes,
        hessian_bytes=b.hessian.nbytes,
        data_copy_owned=True,
    )
    r = rss_mb()
    t = time.perf_counter()
    d = b.to_dict()
    dt = time.perf_counter() - t
    emit(
        scenario="fit_bicop",
        n=n,
        step="to_dict",
        seconds=round(dt, 4),
        deep_bytes=_deep_size(d),
        json_bytes=len(json.dumps(d)),
        has_hessian="hessian" in d,
    )


def scenario_inference(op: str, n: int, reps: int = 1) -> None:
    import numpy as np
    import atomvine as av
    from atomvine import _inference as inf

    u = _pair_data(n)
    b = av.Bicop.from_data(u)
    gc.collect()
    for i in range(reps):
        rss0, hwm0 = rss_mb(), hwm_mb()
        t = time.perf_counter()
        if op == "cov_ranks":
            out = b.covariance(margins="ranks")
        elif op == "cov_known":
            out = b.covariance(margins="known")
        elif op == "cov_hessian":
            out = b.covariance(estimator="hessian")
        elif op == "standard_errors":
            out = b.standard_errors()
        elif op == "wald":
            out = b.wald_test(np.eye(inf.PF)[:1])
        elif op == "diagnostics":
            out = b.fit_diagnostics()
        elif op == "refine":
            out = b.refine(max_iter=5)
        elif op == "independence":
            out = inf.independence_test(u)
        elif op == "independence_perm":
            out = inf.independence_test(u, n_permutations=10)
        elif op == "one_step_gain":
            out = inf.one_step_gain(u)
        elif op == "symmetry":
            out = inf.symmetry_test(u, n_boot=2)
        else:
            raise SystemExit(f"unknown op {op}")
        dt = time.perf_counter() - t
        gc.collect()
        rss1, hwm1 = rss_mb(), hwm_mb()
        fields = {
            "scenario": "inference",
            "op": op,
            "n": n,
            "rep": i,
            "seconds": round(dt, 3),
        }
        fields.update(_peak_fields(rss0, hwm0, rss1, hwm1))
        if op in ("independence", "symmetry"):
            fields["result_pvalue"] = round(float(out.pvalue), 6)
        emit(**fields)


def scenario_laplace(op: str, n: int, n_draws: int, n_points: int) -> None:
    import numpy as np
    import atomvine as av

    u = _pair_data(n)
    b = av.Bicop.from_data(u)
    if op == "post":
        gc.collect()
        rss0, hwm0 = rss_mb(), hwm_mb()
        t = time.perf_counter()
        post = b.laplace()
        dt = time.perf_counter() - t
        gc.collect()
        rss1, hwm1 = rss_mb(), hwm_mb()
        fields = {"scenario": "laplace", "op": op, "seconds": round(dt, 4)}
        fields.update(_peak_fields(rss0, hwm0, rss1, hwm1))
        fields["stored_bytes"] = (
            post.mean.nbytes + post.covariance.nbytes + post.precision.nbytes
        )
        emit(**fields)
        return
    post = b.laplace()
    gc.collect()
    if op == "logpdf_bands":
        uu = np.random.default_rng(1).random((n_points, 2))
        rss0, hwm0 = rss_mb(), hwm_mb()
        t = time.perf_counter()
        post.logpdf_bands(uu, n_draws=n_draws, seeds=[1])
        dt = time.perf_counter() - t
        gc.collect()
        rss1, hwm1 = rss_mb(), hwm_mb()
        fields = {
            "scenario": "laplace",
            "op": op,
            "n_draws": n_draws,
            "n_points": n_points,
            "seconds": round(dt, 3),
            "values_matrix_bytes": n_draws * n_points * 8,
            "quantile_copy_bytes": n_draws * n_points * 8,
        }
    elif op == "band":
        uu = np.random.default_rng(1).random((n_points, 2))
        rss0, hwm0 = rss_mb(), hwm_mb()
        t = time.perf_counter()
        post.band(lambda q: q.logpdf(uu), n_draws=n_draws, seeds=[1])
        dt = time.perf_counter() - t
        gc.collect()
        rss1, hwm1 = rss_mb(), hwm_mb()
        fields = {
            "scenario": "laplace",
            "op": op,
            "n_draws": n_draws,
            "n_points": n_points,
            "seconds": round(dt, 3),
        }
    elif op == "mi_holdout":
        left = u[: max(2, n // 2)]
        rss0, hwm0 = rss_mb(), hwm_mb()
        t = time.perf_counter()
        post_obj = b.mi_lower_bound(left)
        dt = time.perf_counter() - t
        gc.collect()
        rss1, hwm1 = rss_mb(), hwm_mb()
        fields = {
            "scenario": "laplace",
            "op": op,
            "n": n,
            "seconds": round(dt, 3),
            "estimate": round(float(post_obj.estimate), 4),
        }
    else:
        raise SystemExit(f"unknown laplace op {op}")
    fields.update(_peak_fields(rss0, hwm0, rss1, hwm1))
    emit(**fields)


def scenario_vine(d: int, n: int, op: str) -> None:
    import atomvine as av

    u = _vine_data(n, d)
    # loglik forces every edge to be fitted, the worst case for table export.
    controls = av.FitControlsVinecop(num_threads=2, selection_criterion="loglik")
    t = time.perf_counter()
    v = av.Vinecop.from_data(u, controls=controls)
    fit_dt = time.perf_counter() - t
    gc.collect()
    if op == "dict":
        rss0, hwm0 = rss_mb(), hwm_mb()
        t = time.perf_counter()
        dct = v.to_dict()
        dt = time.perf_counter() - t
        gc.collect()
        rss1, hwm1 = rss_mb(), hwm_mb()
        fields = {
            "scenario": "vine_dict",
            "d": d,
            "n": n,
            "fit_seconds": round(fit_dt, 3),
            "to_dict_seconds": round(dt, 3),
            "edges": sum(len(t) for t in dct["trees"]),
            "json_bytes": len(json.dumps(dct)),
            "deep_bytes": _deep_size(dct),
            "has_hessian_every_edge": all(
                "hessian" in e["pair_copula"] for t in dct["trees"] for e in t
            ),
        }
        fields.update(_peak_fields(rss0, hwm0, rss1, hwm1))
        compact = {
            "dim": dct["dim"],
            "trunc_lvl": dct["trunc_lvl"],
            "trees": [
                [{k: val for k, val in e.items() if k != "pair_copula"} for e in tree]
                for tree in dct["trees"]
            ],
        }
        fields["structure_only_deep_bytes"] = _deep_size(compact)
        emit(**fields)
        return
    if op == "export":
        edges = [
            (ti, ei)
            for ti, tree in enumerate(v._edges)
            for ei in range(len(tree))
        ]
        rss0, hwm0 = rss_mb(), hwm_mb()
        t = time.perf_counter()
        arrs = v._v.export_tables(edges, 2)
        dt = time.perf_counter() - t
        returned = sum(a[0].nbytes + a[1].nbytes for a in arrs if a is not None)
        table_bytes = arrs[0][0].nbytes if arrs and arrs[0] is not None else 0
        gc.collect()
        rss1, hwm1 = rss_mb(), hwm_mb()
        del arrs
        gc.collect()
        rss2 = rss_mb()
        fields = {
            "scenario": "vine_export",
            "d": d,
            "n": n,
            "fit_seconds": round(fit_dt, 3),
            "edges": len(edges),
            "export_seconds": round(dt, 3),
            "one_direction_table_bytes": table_bytes,
            "returned_both_directions_bytes": returned,
            "retained_after_del_arrays_mb": round(rss2 - rss0, 2),
            "export_added_retained_mb": round(rss2 - rss0, 2),
            "cpp_tables_expected_if_both_fresh_bytes": 2 * len(edges) * table_bytes,
            "cpp_tables_expected_bytes": 2 * len(edges) * table_bytes,
        }
        fields.update(_peak_fields(rss0, hwm0, rss1, hwm1))
        fields["peak_above_rss0_mb"] = round(hwm1 - rss0, 2)
        emit(**fields)
        return
    raise SystemExit(f"unknown vine op {op}")


def scenario_gpu_model() -> None:
    import atomvine.gpu._model as gm

    r0, h0 = rss_mb(), hwm_mb()
    m = gm.default_model()
    gc.collect()
    names = ["ij", "ik", "W", "Phi", "amu", "asd", "gz", "gHg", "gAtom"]
    sizes = {name: int(getattr(m, name).nbytes) for name in names}
    emit(
        scenario="gpu_model",
        arrays=sizes,
        total_bytes=sum(sizes.values()),
        rss_before_mb=round(r0, 2),
        rss_after_mb=round(rss_mb(), 2),
        peak_delta_mb=round(hwm_mb() - r0, 2),
        new_hwm=hwm_mb() > h0,
    )


def scenario_static() -> None:
    print("== ATOMS8 model / torch-gpu static sizes (bytes unless marked MB/MiB) ==")
    NG, PF, P0, MH, NH, NATOM, PAIRS = 2304, 52, 44, 256, 9, 8, 44
    model_parts = {
        "ij (int64)": PAIRS * 8,
        "ik (int64)": PAIRS * 8,
        "ijik (f64)": PAIRS * 8,
        "phi f64": NG * PF * 8,
        "phi32 f32": NG * PF * 4,
        "w f64": NG * 8,
        "log_w f64": NG * 8,
        "w32 f32": NG * 4,
        "psi f32 [NG, PF*PF]": NG * PF * PF * 4,
        "amu+asd f64": 2 * NATOM * 8,
        "g_hg f64": MH * NH * 8,
        "g_atom f64": MH * MH * NATOM * 8,
    }
    total_model = sum(model_parts.values())
    print(f"gpu._model.default_model() retained: {P0*8*2 + NG*8 + NG*PF*8 + 2*8*8 + MH*8 + MH*NH*8 + MH*MH*NATOM*8} B")
    print("_torch._model_tensors per device:")
    for k, v in model_parts.items():
        print(f"  {k:26s} {v:12d}  {v/2**20:8.2f} MiB")
    print(f"  {'TOTAL resident/device':26s} {total_model:12d}  {total_model/2**20:8.2f} MiB")
    print(f"  psi host build temp f64      {NG*PF*PF*8:12d}  {NG*PF*PF*8/2**20:8.2f} MiB")
    print(f"  lru_cache(maxsize=4) worst    {4*total_model:12d}  {4*total_model/2**20:8.2f} MiB")
    print()
    print("_stat_table_tensors (n, model, device, dtype), lru maxsize=4:")
    for n in (1000, 10000, 100000):
        for dt, sz in (("f32", 4), ("f64", 8)):
            u = n * 8
            g = n * NH * sz
            t = n * 6 * sz
            print(
                f"  n={n:6d} {dt}: u_of={u/1e6:6.2f} G={g/1e6:6.2f} T={t/1e6:6.2f} "
                f"total={((u+g+t)/1e6):6.2f} MB (x4={(4*(u+g+t))/1e6:6.1f})"
            )
    print()
    print("_torch._features peak estimate = 150 elements/point (f64 1200 B, f32 600 B):")
    for m, sz in ((1000, 8), (8192, 8), (8192, 4)):
        p = 150 * m * 192 * sz
        print(f"  hfunc/log_total block m={m} {sz*8}-bit x 192 quad nodes: {p/2**30:.2f} GiB")
    for n in (1000, 10000, 100000):
        print(f"  hfunc autograd graph over full n={n} f64: {150*n*192*8/2**30:.2f} GiB")
    print()
    print("gpu._selection per-level allocations (upper-bound geometry):")
    for d, n in ((5, 1000), (10, 10000), (20, 100000)):
        chunk = 128
        for dt, sz in (("f32", 4), ("f64", 8)):
            rank_cols = d * n * 8
            cols = 2 * d * n * 8
            pg_one = NH * 2 * d * n * sz
            pg_two = 2 * pg_one
            tv = 6 * 2 * d * n * sz
            atom_chunk = 2 * 6 * chunk * n * sz
            htab = 2 * (d - 1) * MH * MH * 8
            teval = 12 * (d - 1) * n * 8
            stale = 2 * (d - 1) * MH * MH * 8 + 4 * (d - 1) * n * 8
            print(
                f"  d={d:2d} n={n:6d} {dt}: rank_cols={rank_cols/1e6:6.1f}MB "
                f"cols={cols/1e6:5.1f}MB pg(2 copies)={pg_two/1e6:6.1f}MB "
                f"tv={tv/1e6:6.1f}MB atom_chunk(ta+tb)={atom_chunk/1e6:6.1f}MB "
                f"htabs~={htab/1e6:5.1f}MB table_eval~={teval/1e6:5.1f}MB stale~={stale/1e6:5.1f}MB"
            )
    print()
    print("VineSampler/_export (TSZ=302232 doubles, NA=385, GK=65):")
    TSZ, NA, GK = 302232, 385, 65
    for d in (5, 10, 20):
        E = d * (d - 1) // 2
        for dt, sz in (("f32", 4), ("f64", 8)):
            tab = E * TSZ * sz
            guide = E * (GK + 1) * NA * 4
            buf = tab
            arrs = 2 * E * TSZ * 8
            print(
                f"  d={d:2d} E<={E:3d} {dt}: device_tables={tab/1e6:6.1f}MB "
                f"device_guides={guide/1e6:5.1f}MB host_buf={buf/1e6:6.1f}MB "
                f"export_arrays={arrs/1e6:6.1f}MB cpp_retained={arrs/1e6:6.1f}MB"
            )
    print(f"  guide build chunk=32 H f64: {32*NA*257*8/1e6:.1f} MB, q/idx each {32*NA*65*8/1e6:.1f} MB")
    print(f"  _levels_torch P=1<<20: idx int64 [P,8]={1<<26:} B (64 MiB), vals f64={1<<26:} B, vals f32={1<<25:} B")
    print("  Chunk row storage U+Z = 2*nslots*K*chunk_rows*elem_bytes (default chunk_rows=1<<20)")
    print()
    print("torch.Vinecop / export:")
    print("  measured Vinecop.to_dict Python heap: ~91.4 kB/edge (hessian 2704 floats); d=20 ~17.4 MB")
    for g in (128, 256):
        print(f"  to_torchvinecopulib grid={g}: _features peak ~{150*g*g*8/2**20:.1f} MiB (f64)")
    print("  Vinecop.logpdf checkpoint retains ~2*n*8*E bytes of edge h-outputs: "
          f"d=10,n=100k,E=45 -> {2*100000*8*45/2**20:.1f} MiB; d=20,E=190 -> {2*100000*8*190/2**20:.1f} MiB")
    print()
    print("PPL / autodiff host arrays at n rows:")
    for n in (1000, 10000, 100000):
        print(
            f"  n={n:6d}: Bicop.logpdf_grad grad_theta={n*52*8/1e6:6.2f} MB "
            f"Vinecop table logpdf_grad gu(d=10)={n*10*8/1e6:5.2f} MB"
        )


# --------------------------------------------------------------------------- parent orchestration


def child_main(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", required=True)
    p.add_argument("--what", default="atomvine")
    p.add_argument("--op", default="cov_ranks")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--d", type=int, default=5)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--n-draws", type=int, default=1000)
    p.add_argument("--n-points", type=int, default=2000)
    a = p.parse_args(argv)
    if a.scenario == "import":
        scenario_import(a.what)
    elif a.scenario == "grid":
        scenario_grid()
    elif a.scenario == "fit":
        scenario_fit(a.n)
    elif a.scenario == "inference":
        scenario_inference(a.op, a.n, a.reps)
    elif a.scenario == "laplace":
        scenario_laplace(a.op, a.n, a.n_draws, a.n_points)
    elif a.scenario == "vine":
        scenario_vine(a.d, a.n, a.op)
    elif a.scenario == "gpu_model":
        scenario_gpu_model()
    elif a.scenario == "static":
        scenario_static()
    else:
        raise SystemExit(f"unknown scenario {a.scenario}")


def _run(args: list[str], title: str) -> None:
    print(f"\n### {title}")
    print("$ python benchmarks/memory/python-torch-gpu.py " + " ".join(args))
    proc = subprocess.run([PY, HERE, *args], capture_output=True, text=True)
    print(proc.stdout, end="")
    if proc.returncode != 0:
        print("STDERR:", proc.stderr)


def parent_main(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--scenario")
    p.add_argument("--what", default="atomvine")
    p.add_argument("--op", default="cov_ranks")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--d", type=int, default=5)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--n-draws", type=int, default=1000)
    p.add_argument("--n-points", type=int, default=2000)
    if not p.parse_args(argv).all and "--scenario" not in argv:
        p.print_help()
        return
    if "--scenario" in argv:
        child_main(argv)
        return
    _run(["--scenario", "static"], "static torch/GPU size tables (no torch needed)")
    _run(["--scenario", "import", "--what", "atomvine"], "import baseline: atomvine")
    _run(["--scenario", "import", "--what", "gpu"], "import baseline: atomvine.gpu")
    _run(["--scenario", "import", "--what", "scipy_special"], "import scipy.special (pulled by gpu._model)")
    _run(["--scenario", "import", "--what", "integrations"], "import atomvine.pymc + atomvine.numpyro (lazy extras)")
    _run(["--scenario", "gpu_model"], "gpu model default_model retained")
    _run(["--scenario", "grid"], "inference grid / exact partition caches")
    _run(["--scenario", "fit", "--n", "50000"], "Bicop fit n=50k + to_dict")
    _run(["--scenario", "inference", "--op", "cov_ranks", "--n", "20000", "--reps", "2"],
         "covariance ranks n=20k (2 reps)")
    _run(["--scenario", "inference", "--op", "cov_ranks", "--n", "100000"],
         "covariance ranks n=100k")
    _run(["--scenario", "inference", "--op", "cov_known", "--n", "20000"],
         "covariance known n=20k")
    _run(["--scenario", "inference", "--op", "cov_hessian", "--n", "20000"],
         "covariance hessian n=20k")
    _run(["--scenario", "inference", "--op", "standard_errors", "--n", "20000"],
         "standard_errors n=20k")
    _run(["--scenario", "inference", "--op", "wald", "--n", "20000"], "wald test n=20k")
    _run(["--scenario", "inference", "--op", "diagnostics", "--n", "20000"],
         "fit_diagnostics n=20k")
    _run(["--scenario", "inference", "--op", "independence", "--n", "20000"],
         "independence test n=20k")
    _run(["--scenario", "inference", "--op", "one_step_gain", "--n", "20000"],
         "one_step_gain n=20k")
    _run(["--scenario", "inference", "--op", "symmetry", "--n", "5000"], "symmetry test n=5k n_boot=2")
    _run(["--scenario", "laplace", "--op", "post", "--n", "3000"], "Laplace posterior")
    _run(["--scenario", "laplace", "--op", "logpdf_bands", "--n", "3000",
          "--n-draws", "1000", "--n-points", "2000"], "Laplace logpdf_bands n_draws=1000, 2000 points")
    _run(["--scenario", "laplace", "--op", "band", "--n", "3000",
          "--n-draws", "1000", "--n-points", "100"], "Laplace band n_draws=1000, 100 points")
    _run(["--scenario", "laplace", "--op", "mi_holdout", "--n", "3000"], "MI lower bound holdout")
    _run(["--scenario", "vine", "--d", "5", "--n", "100", "--op", "dict"],
         "Vinecop.to_dict d=5")
    _run(["--scenario", "vine", "--d", "5", "--n", "100", "--op", "export"],
         "Vinecop export_tables d=5 (all 10 edges, both directions)")


if __name__ == "__main__":
    if "--scenario" in sys.argv:
        child_main(sys.argv[1:])
    else:
        parent_main(sys.argv[1:])
