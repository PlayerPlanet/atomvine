"""Memory measurements for vine selection, fixed-structure fitting and structure search.

Every case runs in a fresh subprocess so the C++ statics, the persistent worker pool and
the h-table block pool start cold.  The parent records peak RSS with ``/usr/bin/time -v``
and merges it with the child's own ``psutil``/``resource.getrusage`` numbers.  Data are
generated with NumPy only (no SciPy import) to keep the Python baseline small.

Examples:
  python benchmarks/memory/selection-structure.py --suite dissmann
  python benchmarks/memory/selection-structure.py --suite fixed
  python benchmarks/memory/selection-structure.py --suite search
  python benchmarks/memory/selection-structure.py --suite core
  python benchmarks/memory/selection-structure.py --suite mixed
  python benchmarks/memory/selection-structure.py --suite python
  python benchmarks/memory/selection-structure.py --case search_d10_n10000_M20_t4
  python benchmarks/memory/selection-structure.py --suite all
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MIB = 2**20


# ---- helpers ---------------------------------------------------------------------------


def rss_mib() -> float:
    return psutil.Process().memory_info().rss / MIB


def peak_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def trim_heap() -> None:
    """Return free glibc heap pages to the OS (does not free C++ live/thread-local buffers)."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
    except Exception:
        pass


def dvine_matrix(d: int) -> np.ndarray:
    M = np.zeros((d, d), dtype=np.int64)
    for e in range(d - 1):
        M[d - 1 - e, e] = e + 1
        for t in range(d - 1 - e):
            M[t, e] = e + 2 + t
    M[0, d - 1] = d
    return M


def make_data(d: int, n: int, seed: int = 0, rho: float = 0.6) -> np.ndarray:
    """Gaussian AR(1) copula pseudo-observations, generated one column at a time."""
    rng = np.random.default_rng(seed)
    u = np.empty((n, d), dtype=np.float64)
    prev = None
    s = float(np.sqrt(1.0 - rho * rho))
    for j in range(d):
        z = rng.standard_normal(n)
        x = z if prev is None else rho * prev + s * z
        prev = x
        ranks = np.argsort(np.argsort(x, kind="stable"), kind="stable")
        denom = float(n + 1)
        u[:, j] = (ranks + 1.0) / denom
        del z
    return u


def base_record(case: str, params: dict) -> dict:
    return {
        "case": case,
        "params": params,
        "rss_import_mib": round(rss_mib(), 2),
    }


def finish_record(rec: dict, rss_data: float, t0: float, extra: dict | None = None) -> dict:
    rec.update(extra or {})
    rec["rss_data_mib"] = round(rss_data, 2)
    rec["rss_end_mib"] = round(rss_mib(), 2)
    rec["peak_mib"] = round(peak_mib(), 2)
    rec["seconds"] = round(time.perf_counter() - t0, 3)
    rec["threads_in_proc"] = psutil.Process().num_threads()
    return rec


def finish_after_cleanup(rec: dict) -> dict:
    gc.collect()
    trim_heap()
    rec["rss_after_cleanup_mib"] = round(rss_mib(), 2)
    rec["peak_mib"] = round(peak_mib(), 2)
    return rec


# ---- cases -----------------------------------------------------------------------------


def case_static(case: str, params: dict) -> dict:
    rec = base_record(case, params)
    av = __import__("atomvine")
    u = np.array([[0.2, 0.3], [0.4, 0.5], [0.6, 0.7], [0.8, 0.9]], dtype=np.float64)
    rec["rss_cold_mib"] = round(rss_mib(), 2)
    t0 = time.perf_counter()
    b = av.Bicop.from_data(u)
    rec["rss_after_pair_fit_mib"] = round(rss_mib(), 2)
    b.hfunc1(u)
    rec["rss_after_h1_mib"] = round(rss_mib(), 2)
    b.hfunc2(u)
    rec["rss_after_h2_mib"] = round(rss_mib(), 2)
    del b
    return finish_after_cleanup(finish_record(rec, rec["rss_cold_mib"], t0))


def case_layout(case: str, params: dict) -> dict:
    from atomvine import _core

    rec = base_record(case, params)
    lay = _core.table_layout()
    cond, run = int(lay["cond"]), int(lay["run"])
    stride = int(lay["stride"])
    ns = stride * 3
    per_dir = (run + 1) * ns * 8
    rec.update(
        {
            "layout": lay,
            "table_bytes_one_direction": per_dir,
            "table_bytes_both_directions": 2 * per_dir,
            "table_mib_one_direction": round(per_dir / MIB, 3),
        }
    )
    rec.update(
        {
            "rss_data_mib": rec["rss_import_mib"],
            "rss_end_mib": round(rss_mib(), 2),
            "peak_mib": round(peak_mib(), 2),
            "seconds": 0.0,
            "threads_in_proc": psutil.Process().num_threads(),
        }
    )
    return finish_after_cleanup(rec)


def case_from_data(case: str, params: dict) -> dict:
    import atomvine as av

    rec = base_record(case, params)
    d, n, thr = int(params["d"]), int(params["n"]), int(params["threads"])
    fixed = params.get("mode") == "fixed"
    u = make_data(d, n)
    rss_data = rss_mib()
    ctl = av.FitControlsVinecop(num_threads=thr)
    matrix = dvine_matrix(d) if fixed else None
    t0 = time.perf_counter()
    v = av.Vinecop.from_data(u, controls=ctl, matrix=matrix)
    rec["candidate_fits"] = int(v.fit_stats["candidate_fits"])
    rec["npars"] = float(v.npars)
    # Keep v alive through rss_end, then drop it and trim free heap.
    out = finish_record(rec, rss_data, t0)
    del v
    return finish_after_cleanup(out)


def case_search(case: str, params: dict) -> dict:
    import atomvine as av

    rec = base_record(case, params)
    d, n, thr, M = (
        int(params["d"]),
        int(params["n"]),
        int(params["threads"]),
        int(params["M"]),
    )
    u = make_data(d, n)
    rss_data = rss_mib()
    ctl = av.FitControlsVinecop(num_threads=thr)
    t0 = time.perf_counter()
    res = av.select_structure(
        u,
        n_structures=M,
        trunc_lvl=params.get("trunc_lvl"),
        include_dissmann=bool(params.get("include_dissmann", True)),
        mcs_alpha=None if params.get("mcs_alpha", 0.05) is None else float(params.get("mcs_alpha", 0.05)),
        refit=bool(params.get("refit", True)),
        controls=ctl,
        seed=0,
    )
    rec.update(
        {
            "n_candidates": len(res.structures),
            "losses_shape": list(res.losses.shape),
            "losses_mib": round(res.losses.nbytes / MIB, 3),
            "best_index": int(res.best_index),
            "mcs_size": None if res.mcs is None else int(len(res.mcs)),
            "best_trunc_lvl": int(res.best.trunc_lvl),
        }
    )
    out = finish_record(rec, rss_data, t0)
    del res
    return finish_after_cleanup(out)


def case_core_fit(case: str, params: dict) -> dict:
    from atomvine import _core, FitControlsVinecop
    from atomvine._structure import RVineStructure, _edges_from_matrix

    rec = base_record(case, params)
    d, n, thr, M = (
        int(params["d"]),
        int(params["n"]),
        int(params["threads"]),
        int(params["M"]),
    )
    u = make_data(d, n)
    n_val = int(round(float(params.get("holdout", 0.25)) * n))
    u_train = np.ascontiguousarray(u[: n - n_val])
    u_val = np.ascontiguousarray(u[n - n_val :]) if n_val else np.empty((0, d), dtype=np.float64)
    # Build M structures: distinct uniform samples, or M references to one D-vine.
    if params.get("same"):
        mats = [dvine_matrix(d)]
        structures = [RVineStructure.from_matrix(mats[0])]
    else:
        structures = [RVineStructure.sample(d, seeds=[1000 + i]) for i in range(M)]
        mats = [s.matrix for s in structures]
    plans = [_edges_from_matrix(m, d, validate=False) for m in mats]
    if params.get("same"):
        plans = plans * M
        structures = structures * M
    ctl_py = FitControlsVinecop(num_threads=thr, trunc_lvl=params.get("trunc_lvl"))
    ctl_core = ctl_py._to_core_vine()
    rss_data = rss_mib()
    t0 = time.perf_counter()
    cores, losses = _core.Vinecop.fit_structures(u_train, plans, ctl_core, u_val)
    rec.update(
        {
            "M_structures": len(plans),
            "n_val": int(u_val.shape[0]),
            "losses_mib": round(float(losses.nbytes) / MIB, 3),
            "core_count": len(cores),
        }
    )
    out = finish_record(rec, rss_data, t0)
    del cores, losses, plans, structures, mats
    return finish_after_cleanup(out)


def case_mixed(case: str, params: dict) -> dict:
    import warnings

    warnings.filterwarnings("ignore")
    import atomvine as av
    from atomvine.experimental import FitControlsSink4

    rec = base_record(case, params)
    d, n, thr = int(params["d"]), int(params["n"]), int(params["threads"])
    fams = tuple(params["families"].split("+"))
    mode = params.get("mode", "fixed")
    M = int(params.get("M", 1))
    u = make_data(d, n)
    rss_data = rss_mib()
    s4 = FitControlsSink4(auto=False, lam=3.0, q=4.0) if "sink4" in fams else None
    ctl = av.FitControlsVinecop(
        num_threads=thr,
        family_set=fams,
        sink4_controls=s4,
        trunc_lvl=params.get("trunc_lvl"),
    )
    t0 = time.perf_counter()
    if mode == "fixed":
        v = av.Vinecop.from_data(u, controls=ctl, matrix=dvine_matrix(d))
        rec["families"] = v.families
        out = finish_record(rec, rss_data, t0)
        del v
    else:
        res = av.select_structure(
            u,
            n_structures=M,
            include_dissmann=False,
            mcs_alpha=None,
            refit=False,
            controls=ctl,
            seed=0,
        )
        rec["families"] = res.best.families
        rec["losses_mib"] = round(res.losses.nbytes / MIB, 3)
        out = finish_record(rec, rss_data, t0)
        del res
    return finish_after_cleanup(out)


def _deep_size(obj, seen=None) -> int:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes) + 96
    total = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for k, v in obj.items():
            total += _deep_size(k, seen) + _deep_size(v, seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for x in obj:
            total += _deep_size(x, seen)
    elif hasattr(obj, "__dict__"):
        total += _deep_size(obj.__dict__, seen)
    return total


def case_python(case: str, params: dict) -> dict:
    from atomvine._structure import RVineStructure, _edges_from_matrix

    rec = base_record(case, params)
    d, n, M = int(params["d"]), int(params["n"]), int(params["M"])
    n_val = int(np.floor(0.25 * n))
    structures = [RVineStructure.sample(d, seeds=[1000 + i]) for i in range(M)]
    plans = [_edges_from_matrix(s.matrix, d, validate=False) for s in structures]
    losses = np.empty((n_val, M), dtype=np.float64)
    u_train = np.empty((n - n_val, d), dtype=np.float64)
    u_val = np.empty((n_val, d), dtype=np.float64)
    perm = np.empty(n, dtype=np.int64)
    rec.update(
        {
            "structures_bytes": _deep_size(structures),
            "plans_bytes": _deep_size(plans),
            "losses_bytes": int(losses.nbytes),
            "split_copies_bytes": int(u_train.nbytes + u_val.nbytes),
            "perm_bytes": int(perm.nbytes),
            "total_python_side_bytes": _deep_size(structures)
            + _deep_size(plans)
            + int(losses.nbytes + u_train.nbytes + u_val.nbytes + perm.nbytes),
            "mcs_delta_buffer_bytes": int(n_val * 8),
        }
    )
    # Release the probe arrays before reporting.
    del structures, plans, losses, u_train, u_val, perm
    rec.update(
        {
            "rss_data_mib": rec["rss_import_mib"],
            "rss_end_mib": round(rss_mib(), 2),
            "peak_mib": round(peak_mib(), 2),
            "seconds": 0.0,
            "threads_in_proc": psutil.Process().num_threads(),
        }
    )
    return finish_after_cleanup(rec)


# ---- suite definitions -----------------------------------------------------------------


def define_cases() -> dict:
    cases: dict[str, tuple[str, dict]] = {}
    cases["static_grid"] = (case_static, {})
    cases["table_layout"] = (case_layout, {})

    # Dissmann selection (from_data without matrix).
    for d, n, thr in [
        (5, 1000, 4),
        (10, 1000, 4),
        (10, 10000, 1),
        (10, 10000, 4),
        (10, 10000, 16),
        (10, 100000, 4),
        (10, 100000, 16),
        (20, 1000, 4),
        (20, 10000, 4),
        (20, 100000, 4),
    ]:
        name = f"diss_d{d}_n{n}_t{thr}"
        cases[name] = (
            case_from_data,
            {"d": d, "n": n, "threads": thr, "mode": "dissmann"},
        )

    # Fixed-structure fits (D-vine matrix).
    for d, n, thr in [
        (5, 1000, 4),
        (10, 1000, 4),
        (10, 10000, 4),
        (10, 10000, 16),
        (10, 100000, 4),
        (10, 100000, 16),
        (20, 1000, 4),
        (20, 10000, 4),
        (20, 100000, 4),
    ]:
        name = f"fixed_d{d}_n{n}_t{thr}"
        cases[name] = (
            case_from_data,
            {"d": d, "n": n, "threads": thr, "mode": "fixed"},
        )

    # Full select_structure calls.
    search_cfgs = [
        (5, 1000, 4, 20),
        (10, 1000, 4, 20),
        (10, 1000, 4, 50),
        (10, 10000, 4, 10),
        (10, 10000, 4, 20),
        (10, 10000, 4, 50),
        (10, 100000, 4, 10),
        (20, 1000, 4, 10),
        (20, 10000, 4, 10),
        (20, 10000, 4, 20),
        (20, 100000, 4, 10),
    ]
    for d, n, thr, M in search_cfgs:
        name = f"search_d{d}_n{n}_M{M}_t{thr}"
        cases[name] = (
            case_search,
            {"d": d, "n": n, "threads": thr, "M": M},
        )
    cases["search_d10_n10000_M20_t4_refitFalse"] = (
        case_search,
        {"d": 10, "n": 10000, "threads": 4, "M": 20, "refit": False},
    )
    cases["search_d10_n10000_M20_t4_nomcs"] = (
        case_search,
        {"d": 10, "n": 10000, "threads": 4, "M": 20, "mcs_alpha": None},
    )
    for k in (1, 2):
        cases[f"search_d10_n10000_M20_t4_trunc{k}"] = (
            case_search,
            {"d": 10, "n": 10000, "threads": 4, "M": 20, "trunc_lvl": k},
        )
    cases["search_d10_n10000_M20_t4_trunc1_nodiss"] = (
        case_search,
        {
            "d": 10,
            "n": 10000,
            "threads": 4,
            "M": 20,
            "trunc_lvl": 1,
            "include_dissmann": False,
        },
    )

    # Direct core fit_structures controls: validation on/off, M scaling, same/distinct.
    for M in (1, 10, 20, 50):
        cases[f"core_d10_n10000_M{M}_t4_val"] = (
            case_core_fit,
            {"d": 10, "n": 10000, "threads": 4, "M": M},
        )
    cases["core_d10_n10000_M20_t4_noval"] = (
        case_core_fit,
        {"d": 10, "n": 10000, "threads": 4, "M": 20, "holdout": 0.0},
    )
    cases["core_d10_n10000_M20_t4_same"] = (
        case_core_fit,
        {"d": 10, "n": 10000, "threads": 4, "M": 20, "same": True},
    )
    for k in (1, 2, 3):
        cases[f"core_d10_n10000_M20_t4_trunc{k}"] = (
            case_core_fit,
            {"d": 10, "n": 10000, "threads": 4, "M": 20, "trunc_lvl": k},
        )
    cases["core_d20_n10000_M10_t4_val"] = (
        case_core_fit,
        {"d": 20, "n": 10000, "threads": 4, "M": 10},
    )
    cases["core_d20_n10000_M10_t4_noval"] = (
        case_core_fit,
        {"d": 20, "n": 10000, "threads": 4, "M": 10, "holdout": 0.0},
    )
    cases["core_d20_n10000_M10_t4_same"] = (
        case_core_fit,
        {"d": 20, "n": 10000, "threads": 4, "M": 10, "same": True},
    )

    # Mixed-family and sink4 edge state.
    for fams, tag in [("atoms8", "atoms8"), ("sink4", "sink4"), ("atoms8+sink4", "mixed")]:
        cases[f"mixed_fixed_d6_n2000_t4_{tag}"] = (
            case_mixed,
            {"d": 6, "n": 2000, "threads": 4, "families": fams, "mode": "fixed"},
        )
    for fams, tag in [("atoms8", "atoms8"), ("sink4", "sink4"), ("atoms8+sink4", "mixed")]:
        cases[f"mixed_search_d5_n1000_M4_t4_{tag}"] = (
            case_mixed,
            {"d": 5, "n": 1000, "threads": 4, "M": 4, "families": fams, "mode": "search"},
        )

    cases["python_d20_n100000_M100"] = (
        case_python,
        {"d": 20, "n": 100000, "M": 100},
    )
    cases["python_d10_n10000_M100"] = (
        case_python,
        {"d": 10, "n": 10000, "M": 100},
    )
    return cases


SUITES = {
    "static": ["static_grid", "table_layout"],
    "dissmann": [k for k in define_cases() if k.startswith("diss_")],
    "fixed": [k for k in define_cases() if k.startswith("fixed_")],
    "search": [
        k
        for k in define_cases()
        if k.startswith("search_")
    ],
    "core": [k for k in define_cases() if k.startswith("core_")],
    "mixed": [k for k in define_cases() if k.startswith("mixed_")],
    "python": [k for k in define_cases() if k.startswith("python_")],
}


def child(case: str) -> int:
    cases = define_cases()
    fn, params = cases[case]
    rec = fn(case, params)
    rec["host"] = platform.node()
    rec["python"] = platform.python_version()
    print("RESULT_JSON " + json.dumps(rec), flush=True)
    return 0


def parent_run(names: list[str], timeout: float) -> list[dict]:
    results = []
    for name in names:
        cmd = ["/usr/bin/time", "-v", sys.executable, str(Path(__file__)), "--case", name]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"FAILED {name}: {proc.stderr[-2000:]}", file=sys.stderr, flush=True)
            continue
        rec = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON "):
                rec = json.loads(line[len("RESULT_JSON ") :])
        if rec is None:
            print(f"NO JSON for {name}: {proc.stdout[-1000:]}", file=sys.stderr, flush=True)
            continue
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", proc.stderr)
        if m:
            rec["time_v_peak_mib"] = round(int(m.group(1)) / 1024.0, 2)
        rec["wall_s"] = round(wall, 3)
        results.append(rec)
        print(json.dumps(rec), flush=True)
    return results


def summarize(results: list[dict]) -> None:
    print(
        f"\n{'case':<44}{'peak':>9}{'rss_data':>9}{'end':>9}{'clean':>9}"
        f"{'peak-data':>10}{'clean-imp':>10}{'wall':>8}",
        flush=True,
    )
    for r in results:
        data = r.get("rss_data_mib", 0.0)
        print(
            f"{r['case']:<44}{r.get('peak_mib', 0):>9.1f}{data:>9.1f}"
            f"{r.get('rss_end_mib', 0):>9.1f}{r.get('rss_after_cleanup_mib', 0):>9.1f}"
            f"{r.get('peak_mib', 0) - data:>10.1f}"
            f"{r.get('rss_after_cleanup_mib', 0) - r.get('rss_import_mib', 0):>10.1f}"
            f"{r.get('wall_s', 0):>8.2f}",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", help="run one case in this process and print JSON")
    ap.add_argument("--suite", default="", help="one of: " + ", ".join(sorted(SUITES)) + ", all")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--json-out", help="write raw JSONL results")
    args = ap.parse_args()
    if args.case:
        return child(args.case)
    names = []
    if not args.suite:
        args.suite = "all"
    selected = sorted(SUITES) if args.suite == "all" else args.suite.split(",")
    cases = define_cases()
    for s in selected:
        if s not in SUITES:
            raise SystemExit(f"unknown suite {s!r}; choose from {sorted(SUITES)}")
        names.extend(SUITES[s])
    missing = [n for n in names if n not in cases]
    if missing:
        raise SystemExit(f"unknown cases: {missing}")
    results = parent_run(names, args.timeout)
    summarize(results)
    if args.json_out:
        Path(args.json_out).write_text("\n".join(json.dumps(r) for r in results) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
