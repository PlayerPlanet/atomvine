"""Performance measurements for sink4 pair fits and mixed-family vines.

Measures, for one build of atomvine (no reference/pyvinecopulib required):
  - Sink4Bicop fixed and automatic fits on representative grids,
  - point evaluation of a fitted sink4 pair copula (logpdf, h, hinv, cdf),
  - mixed ATOMS8/sink4 vine structure selection at d = 5, 8, 10,
  - thread scaling of mixed selection, fixed-structure mixed fitting and mixed logpdf.

Usage:
  python benchmarks/sink4_perf.py --out benchmarks/results/opt_sink4_current.jsonl
  python benchmarks/sink4_perf.py --report benchmarks/results/opt_sink4_current.jsonl \
      benchmarks/results/opt_sink4_baseline.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from dgp import REGISTRY  # noqa: E402

import atomvine as av  # noqa: E402

warnings.simplefilter("ignore", FutureWarning)
from atomvine.experimental import FitControlsSink4, Sink4Bicop  # noqa: E402


def _cpu() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def loadavg() -> float:
    try:
        return os.getloadavg()[0]
    except OSError:
        return float("nan")


def dvine_matrix(d: int) -> np.ndarray:
    M = np.zeros((d, d), dtype=np.int64)
    for e in range(d - 1):
        M[d - 1 - e, e] = e + 1
        for t in range(d - 1 - e):
            M[t, e] = e + 2 + t
    M[0, d - 1] = d
    return M


def three_clusters(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mu = np.array([[-1.5, -1.5], [0.0, 1.5], [1.5, -0.5]])
    return av.to_pseudo_obs(mu[rng.integers(0, 3, n)] + 0.35 * rng.standard_normal((n, 2)))


def timed(fn, reps: int):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        value = fn()
        ts.append(time.perf_counter() - t0)
    return value, float(np.min(ts)), float(np.median(ts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/results/opt_sink4_current.jsonl")
    ap.add_argument("--report", nargs=2)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    if a.report:
        report(*a.report)
        return

    rows: list[dict] = []
    meta = {
        "meta": True,
        "script": "benchmarks/sink4_perf.py",
        "machine": _cpu(),
        "platform": platform.platform(),
        "cores": os.cpu_count(),
        "atomvine": av.__version__,
        "kernels": av.kernel_name(),
        "loadavg_start": loadavg(),
        "reps": a.reps,
    }

    def rec(kind: str, **kw) -> None:
        row = {"kind": kind, **kw}
        rows.append(row)
        print(json.dumps(row), flush=True)

    # ---- pair fits ----
    fit_cases = [
        ("gauss-mixture", 2, 1000),
        ("gauss-mixture", 2, 5000),
        ("gauss-mixture", 2, 10000),
    ]
    for name, d, n in fit_cases:
        dgp = REGISTRY[name](d)
        x = np.ascontiguousarray(av.to_pseudo_obs(dgp.sample(n, 101)))
        for auto in (False, True):
            b, lo, med = timed(
                lambda x=x, auto=auto: Sink4Bicop.from_data(
                    x, FitControlsSink4(auto=auto, num_threads=1)
                ),
                a.reps + 1,
            )
            rec("pair-fit", dgp=name, n=n, auto=auto, min_s=lo, median_s=med, edf=float(b.edf))
    xc = np.ascontiguousarray(three_clusters(5000, 11))
    for auto in (False, True):
        b, lo, med = timed(
            lambda auto=auto: Sink4Bicop.from_data(xc, FitControlsSink4(auto=auto)),
            a.reps + 1,
        )
        rec(
            "pair-fit",
            dgp="three-clusters",
            n=5000,
            auto=auto,
            min_s=lo,
            median_s=med,
            edf=float(b.edf),
        )

    # ---- point evaluation ----
    q = np.random.default_rng(0).random((100_000, 2))
    b = Sink4Bicop.from_data(xc, FitControlsSink4(auto=False))
    for op in ("pdf", "logpdf", "hfunc1", "hfunc2", "hinv1", "cdf"):
        fn = getattr(b, op)
        _, lo, med = timed(lambda fn=fn: fn(q), a.reps + 2)
        rec("eval", op=op, n=len(q), min_s=lo, median_s=med)

    # ---- mixed selection ----
    for d in (5, 8, 10):
        dgp = REGISTRY["gauss-mixture"](d)
        u = av.to_pseudo_obs(dgp.sample(5000, 101))
        for fams, tag in ((("sink4",), "sink4"), (("atoms8", "sink4"), "mixed")):
            v, lo, med = timed(
                lambda u=u, fams=fams: av.Vinecop.from_data(
                    u, av.FitControlsVinecop(family_set=fams, num_threads=1)
                ),
                a.reps,
            )
            rec("selection", d=d, n=5000, family=tag, threads=1, min_s=lo, median_s=med,
                fits=int(v._v.candidate_fits))

    # ---- thread scaling d=8 ----
    d = 8
    dgp = REGISTRY["gauss-mixture"](d)
    u8 = av.to_pseudo_obs(dgp.sample(5000, 101))
    q8 = dgp.sample(100_000, 102)
    M = dvine_matrix(d)
    model = av.Vinecop.from_data(
        u8, av.FitControlsVinecop(family_set=("atoms8", "sink4"), num_threads=4), matrix=M
    )
    model.logpdf(q8[:10], num_threads=1)
    for t in (1, 2, 4, 8, 16):
        _, lo, med = timed(
            lambda t=t: av.Vinecop.from_data(
                u8, av.FitControlsVinecop(family_set=("atoms8", "sink4"), num_threads=t)
            ),
            a.reps,
        )
        rec("threads", op="fit-selection-mixed", threads=t, min_s=lo, median_s=med)
        _, lo, med = timed(
            lambda t=t: av.Vinecop.from_data(
                u8,
                av.FitControlsVinecop(family_set=("atoms8", "sink4"), num_threads=t),
                matrix=M,
            ),
            a.reps,
        )
        rec("threads", op="fit-fixed-mixed", threads=t, min_s=lo, median_s=med)
        _, lo, med = timed(lambda t=t: model.logpdf(q8, num_threads=t), a.reps + 1)
        rec("threads", op="logpdf-mixed", threads=t, min_s=lo, median_s=med)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")


def report(cur_path: str, base_path: str | None = None) -> None:
    def load(path):
        lines = [json.loads(line) for line in open(path) if line.strip()]
        return next(r for r in lines if r.get("meta")), [r for r in lines if not r.get("meta")]

    meta, cur = load(cur_path)
    print(f"machine: {meta['machine']} ({meta['platform']}), kernels={meta['kernels']}")
    if base_path:
        bmeta, base = load(base_path)
        print(
            f"baseline: {bmeta['atomvine']} {bmeta['kernels']} "
            f"(load {bmeta.get('loadavg_start', 0):.1f}; "
            f"current {meta.get('loadavg_start', 0):.1f})"
        )
    else:
        base = []
        bmeta = {}

    def key(r):
        return tuple(
            sorted(
                (k, str(v))
                for k, v in r.items()
                if k not in ("min_s", "median_s", "kind", "edf", "fits")
            )
        )

    bmap = {r["kind"] + "|" + str(key(r)): r for r in base}

    def table(title, kinds, cols, rowfilter=lambda r: True):
        print("\n" + title)
        header_cols = [f"{c} base" for c in cols] + cols + (["speedup"] if base else [])
        print(f"  {'case':<44}" + "".join(f"{c:>14}" for c in header_cols))
        for r in cur:
            if r["kind"] not in kinds or not rowfilter(r):
                continue
            label = f"{r['kind']} " + " ".join(
                f"{k}={r[k]}" for k in ("dgp", "d", "n", "auto", "op", "family", "threads")
                if k in r
            )
            b = bmap.get(r["kind"] + "|" + str(key(r)))
            vals = [r[c] * 1e3 for c in cols]
            bvals = [b[c] * 1e3 for c in cols] if b else []
            line = f"  {label:<44}"
            if b:
                line += "".join(f"{v:14.3f}" for v in bvals)
            line += "".join(f"{v:14.3f}" for v in vals)
            if b and cols == ["min_s"]:
                line += f"{bvals[0] / vals[0]:13.2f}x"
            print(line)

    table("Pair fit times (min ms)", {"pair-fit"}, ["min_s"])
    table("Point evaluation, 100k rows (min ms)", {"eval"}, ["min_s"], lambda r: r["op"] != "pdf")
    table("Mixed-family selection (min ms)", {"selection"}, ["min_s"],
          lambda r: r["threads"] == 1)
    table("Thread scaling (min ms)", {"threads"}, ["min_s"])


if __name__ == "__main__":
    main()
