#!/usr/bin/env python3
"""Memory reproducer for the ATOMS8 core pair fit, h-tables, grids and pair evaluation.

Every measurement is taken in a fresh subprocess.  Within a child process we read
VmRSS/VmHWM from /proc/self/status, reset VmHWM just before the operation (writing "5" to
/proc/self/clear_refs) and call malloc_trim(0) after dropping the result to distinguish live
retained memory from freed-heap pages.  VmHWM deltas are reported in KiB; source-derived
buffer sizes are also computed from the layout constants.

Usage (from the repository root):
    python benchmarks/memory/core-fit-tables.py --suite baseline
    python benchmarks/memory/core-fit-tables.py --suite tables
    python benchmarks/memory/core-fit-tables.py --suite pool
    python benchmarks/memory/core-fit-tables.py --suite eval
    python benchmarks/memory/core-fit-tables.py --mode fit --n 100000 --warm --api core
    python benchmarks/memory/core-fit-tables.py --mode eval --op logpdf --n 1000000

The script only reads the package and prints JSON lines; it writes no files.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

# Layout constants from cpp/include/atomvine/pair.hpp and cpp/src/hfunc.cpp.
NC = 384  # HT_COND
NT = 256  # HT_RUN
NQT = 3  # HT_GL
NB = NT + 1
NR = NT * (NQT + 1) + 1
TS = 3
MS = (NC + 1 + 7) // 8 * 8
NS = MS * TS
GK = 64
TABLE_SIZE = NB * NS
NATOM = 8
NH = 9
NQ = 48
NG = NQ * NQ
PF = 52
PP = 64

GRID_AT_BYTES = (NC + 1) * NATOM * NR * 8
GRID_ATDB_BYTES = (NC + 1) * NATOM * NB * 8
GRID_SMALL_BYTES = (NH * NR + NR + NQT + NR + NB + NH * NB + NB + (NC + 1) * NH) * 8
TABLE_BYTES = TABLE_SIZE * 8
GUIDE_BYTES = (NC + 1) * (GK + 1) * 4
CDF_BYTES = TABLE_BYTES
MODEL_BYTES = (
    NG * PF * 8  # PhiD
    + NG * PP * 4  # PhiF
    + NH * NQ * 8  # HGrid
    + NATOM * NG * 8  # AtomGrid
    + NH * NQ * 8  # HqT (duplicate of HGrid)
    + NATOM * NG * 4  # AtomT (duplicate of PhiF atom columns)
)
SUBGRID_BYTES = (NQ // 2) ** 2 * PP * 4

_libc = None


def _trim() -> None:
    """Return freed glibc heap pages to the OS and collect Python garbage."""
    global _libc
    gc.collect()
    if _libc is None:
        try:
            _libc = ctypes.CDLL("libc.so.6")
            _libc.malloc_trim.argtypes = [ctypes.c_size_t]
            _libc.malloc_trim.restype = ctypes.c_int
        except Exception:
            _libc = False
    if _libc:
        _libc.malloc_trim(0)


def _mem() -> dict[str, int]:
    """VmRSS and VmHWM in KiB from /proc/self/status (Linux)."""
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    k, v = line.split(":")
                    out[k] = int(v.split()[0])
        return out
    except OSError:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"VmRSS": rss, "VmHWM": rss}


def _reset_hwm() -> None:
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def _unit_data(n: int, dependent: bool = True):
    import numpy as np

    rng = np.random.default_rng(12345)
    u = rng.random((n, 2))
    if dependent:
        np.add(u[:, 0], u[:, 1], out=u[:, 1])
        u[:, 1] *= 0.5
    return u


def _theta():
    th = [0.0] * PF
    th[1] = 0.30
    th[2] = 0.10
    th[3] = 0.05
    th[44] = 0.20
    th[45] = -0.10
    th[46] = 0.15
    return th


def _emit(mode: str, **kw) -> None:
    kw = {"mode": mode, **kw}
    print(json.dumps(kw, sort_keys=True))


# ---- child modes -------------------------------------------------------------------------


def mode_import() -> None:
    import numpy as np  # noqa: F401
    import atomvine  # noqa: F401

    _trim()
    m = _mem()
    _emit("import", rss_kib=m["VmRSS"], hwm_kib=m["VmHWM"], threads=_thread_count())


def _thread_count() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def mode_model() -> None:
    import atomvine  # noqa: F401
    from atomvine import _core

    _trim()
    base = _mem()["VmRSS"]
    # Even an all-zero PairCopula constructor touches Model::get() (pair.cpp:219).
    _core.PairCopula([0.0] * PF, 0.0, [], 0)
    _trim()
    delta = _mem()["VmRSS"] - base
    _emit("model", delta_kib=delta, model_bytes=MODEL_BYTES, subgrid_bytes=SUBGRID_BYTES)


def mode_fit(n: int, warm: bool, api: str) -> None:
    from atomvine import _bicop, _core

    if warm:
        # Build Model::get() and the static 24x24 SubGrid, then return to a clean baseline.
        _core.PairCopula.log_partition(_theta())
        tiny = _unit_data(32)
        if api == "core":
            _core.PairCopula.fit(tiny, _core.FitOptions())
        else:
            b = _bicop.Bicop()
            b.fit(tiny)
            del b
        del tiny
    u = _unit_data(n)
    _trim()
    base = _mem()["VmRSS"]
    _reset_hwm()
    if api == "core":
        result = _core.PairCopula.fit(u, _core.FitOptions())
    else:
        result = _bicop.Bicop()
        result.fit(u)
    after = _mem()
    peak = after["VmHWM"] - base
    live = after["VmRSS"] - base
    _trim()
    live_trimmed = _mem()["VmRSS"] - base
    del result
    _trim()
    retained = _mem()["VmRSS"] - base
    _emit(
        "fit",
        n=n,
        api=api,
        warm=warm,
        peak_kib=peak,
        live_kib=live,
        live_trimmed_kib=live_trimmed,
        retained_after_drop_kib=retained,
        input_bytes=u.nbytes,
        fit_copy_bytes=32 * n,
    )


def mode_tables(stage: str) -> None:
    import numpy as np
    from atomvine import _core

    th = _theta()
    A = _core.PairCopula.log_partition(th)
    x = np.array([[0.5, 0.5]], dtype=float)
    warm = None
    target = _core.PairCopula(th, A, [], 0)
    if stage in ("h1", "h2", "guide", "cdf"):
        # Build the process-global Grid (and nothing else on target) before the baseline.
        warm = _core.PairCopula(th, A, [], 0)
        warm.hfunc1(x, 1)
    if stage in ("guide", "cdf"):
        target.hfunc1(x, 1)
    _trim()
    base = _mem()["VmRSS"]
    _reset_hwm()
    if stage in ("h1-cold", "h1"):
        out = target.hfunc1(x, 1)
    elif stage == "h2":
        out = target.hfunc2(x, 1)
    elif stage == "guide":
        out = target.hinv1(x, 1)
    elif stage == "cdf":
        out = target.cdf(x)
    else:
        raise SystemExit(f"unknown stage {stage}")
    after = _mem()
    peak = after["VmHWM"] - base
    live = after["VmRSS"] - base
    _trim()
    live_trimmed = _mem()["VmRSS"] - base
    del out, target
    if warm is not None:
        del warm
    _trim()
    retained = _mem()["VmRSS"] - base
    _emit(
        "tables",
        stage=stage,
        peak_kib=peak,
        live_kib=live,
        live_trimmed_kib=live_trimmed,
        retained_after_drop_kib=retained,
        grid_bytes=GRID_AT_BYTES + GRID_ATDB_BYTES + GRID_SMALL_BYTES,
        table_bytes=TABLE_BYTES,
        guide_bytes=GUIDE_BYTES,
        cdf_bytes=CDF_BYTES,
    )


def mode_eval(op: str, n: int, threads: int) -> None:
    from atomvine import _core

    th = _theta()
    A = _core.PairCopula.log_partition(th)
    c = _core.PairCopula(th, A, [], 0)
    tiny = _unit_data(4, dependent=False)
    if op == "hfunc1":
        c.hfunc1(tiny, 1)
    elif op == "hfunc2":
        c.hfunc2(tiny, 1)
    elif op == "hinv1":
        c.hfunc1(tiny, 1)
        c.hinv1(tiny, 1)
    elif op == "cdf":
        c.hfunc1(tiny, 1)
        c.cdf(tiny)
    elif op == "logpdf":
        pass
    else:
        raise SystemExit(f"unknown op {op}")
    del tiny
    u = _unit_data(n, dependent=False)
    _trim()
    base = _mem()["VmRSS"]
    _reset_hwm()
    if op == "logpdf":
        out = c.logpdf(u)
    elif op == "hfunc1":
        out = c.hfunc1(u, threads)
    elif op == "hfunc2":
        out = c.hfunc2(u, threads)
    elif op == "hinv1":
        out = c.hinv1(u, threads)
    elif op == "cdf":
        out = c.cdf(u)
    after = _mem()
    peak = after["VmHWM"] - base
    live = after["VmRSS"] - base
    out_bytes = out.nbytes
    _trim()
    live_trimmed = _mem()["VmRSS"] - base
    del out
    _trim()
    retained = _mem()["VmRSS"] - base
    _emit(
        "eval",
        op=op,
        n=n,
        threads=threads,
        peak_kib=peak,
        live_kib=live,
        live_trimmed_kib=live_trimmed,
        out_bytes=out_bytes,
        retained_after_drop_kib=retained,
        theory_temp_bytes=(
            40 * n if op in ("logpdf", "cdf") else 8 * n
        ),
        input_bytes=u.nbytes,
    )


def mode_multi(k: int, n: int) -> None:
    from atomvine import _bicop

    u = _unit_data(n)
    q = u[:16]
    _trim()
    base = _mem()["VmRSS"]
    bs = [_bicop.Bicop.from_data(u) for _ in range(k)]
    _trim()
    after_fit = _mem()["VmRSS"] - base
    for b in bs:
        b.hfunc1(q, num_threads=1)
    _trim()
    after_h1 = _mem()["VmRSS"] - base
    for b in bs:
        b.hfunc2(q, num_threads=1)
    _trim()
    after_h2 = _mem()["VmRSS"] - base
    for b in bs:
        b.cdf(q)
    _trim()
    after_cdf = _mem()["VmRSS"] - base
    del bs
    _trim()
    after_drop = _mem()["VmRSS"] - base
    _emit(
        "multi",
        k=k,
        n=n,
        after_fit_kib=after_fit,
        after_h1_kib=after_h1,
        after_h2_kib=after_h2,
        after_cdf_kib=after_cdf,
        after_drop_kib=after_drop,
        per_bicop_data_bytes=16 * n,
        per_h_table_bytes=TABLE_BYTES,
        per_cdf_table_bytes=CDF_BYTES,
    )


def mode_pool(k: int) -> None:
    import numpy as np
    from atomvine import _core

    th = _theta()
    A = _core.PairCopula.log_partition(th)
    x = np.array([[0.5, 0.5]], dtype=float)
    # Build the shared Grid before the baseline and keep the warm copula alive so that the
    # aligned-block pool is empty when the measured copulas are created.
    warm = _core.PairCopula(th, A, [], 0)
    warm.hfunc1(x, 1)
    _trim()
    base = _mem()["VmRSS"]
    cs = []
    for _ in range(k):
        c = _core.PairCopula(th, A, [], 0)
        c.hfunc1(x, 1)
        cs.append(c)
    _trim()
    live = _mem()["VmRSS"] - base
    del cs
    _trim()
    after_drop = _mem()["VmRSS"] - base
    cs = []
    for _ in range(k):
        c = _core.PairCopula(th, A, [], 0)
        c.hfunc1(x, 1)
        cs.append(c)
    _trim()
    reused_live = _mem()["VmRSS"] - base
    del cs, warm
    _trim()
    final_retained = _mem()["VmRSS"] - base
    _emit(
        "pool",
        k=k,
        live_kib=live,
        retained_after_drop_kib=after_drop,
        recreated_live_kib=reused_live,
        final_retained_kib=final_retained,
        table_bytes=TABLE_BYTES,
        pool_cap_mib=192,
    )


# ---- driver ------------------------------------------------------------------------------

MODES = {
    "import": (mode_import, ["n"]),
}


def _parse_argv(argv: list[str]):
    p = argparse.ArgumentParser()
    p.add_argument("--child", action="store_true")
    p.add_argument("--suite", choices=["baseline", "tables", "pool", "eval"], default=None)
    p.add_argument("--mode", default=None)
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--api", default="core", choices=["core", "python"])
    p.add_argument("--stage", default="h1-cold")
    p.add_argument("--op", default="logpdf")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--json", action="store_true", help="print driver output as JSON lines")
    return p.parse_args(argv)


def _run_child(mode: str, extra: list[str]) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--mode", mode, *extra]
    res = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[2]),
                         capture_output=True, text=True, check=False)
    lines = [l for l in res.stdout.splitlines() if l.strip().startswith("{")]
    if res.returncode != 0 or not lines:
        raise RuntimeError(
            f"child failed ({res.returncode}): {' '.join(cmd)}\n{res.stdout}\n{res.stderr}"
        )
    return json.loads(lines[-1])


def _suite_baseline():
    rows = []
    rows.append(_run_child("import", []))
    rows.append(_run_child("model", []))
    for n in (100, 1000, 10000, 100000):
        rows.append(_run_child("fit", ["--n", str(n), "--warm", "--api", "core"]))
        rows.append(_run_child("fit", ["--n", str(n), "--warm", "--api", "python"]))
    rows.append(_run_child("fit", ["--n", "100000", "--api", "core"]))
    return rows


def _suite_tables():
    rows = []
    for stage in ("h1-cold", "h1", "h2", "guide", "cdf"):
        rows.append(_run_child("tables", ["--stage", stage]))
    rows.append(_run_child("multi", ["--k", "5", "--n", "10000"]))
    return rows


def _suite_pool():
    return [_run_child("pool", ["--k", "4"]), _run_child("pool", ["--k", "90"])]


def _suite_eval():
    rows = []
    for op in ("logpdf", "hfunc1", "hinv1", "cdf"):
        rows.append(_run_child("eval", ["--op", op, "--n", "100000"]))
    for op in ("logpdf", "hfunc1", "cdf"):
        rows.append(_run_child("eval", ["--op", op, "--n", "1000000"]))
    rows.append(_run_child("eval", ["--op", "hfunc1", "--n", "200000", "--threads", "1"]))
    rows.append(_run_child("eval", ["--op", "hfunc1", "--n", "200000", "--threads", "16"]))
    return rows


def main() -> None:
    args = _parse_argv(sys.argv[1:])
    if args.child or (args.mode is not None and args.suite is None):
        if args.mode == "import":
            mode_import()
        elif args.mode == "model":
            mode_model()
        elif args.mode == "fit":
            mode_fit(args.n, args.warm, args.api)
        elif args.mode == "tables":
            mode_tables(args.stage)
        elif args.mode == "eval":
            mode_eval(args.op, args.n, args.threads)
        elif args.mode == "multi":
            mode_multi(args.k, args.n)
        elif args.mode == "pool":
            mode_pool(args.k)
        else:
            raise SystemExit(f"unknown mode {args.mode}")
        return

    suites = {
        "baseline": _suite_baseline,
        "tables": _suite_tables,
        "pool": _suite_pool,
        "eval": _suite_eval,
    }
    if args.suite:
        rows = suites[args.suite]()
    else:
        rows = suites["baseline"]()
    if args.json:
        for r in rows:
            print(json.dumps(r, sort_keys=True))
    else:
        for r in rows:
            print(json.dumps(r, sort_keys=True))


if __name__ == "__main__":
    main()
