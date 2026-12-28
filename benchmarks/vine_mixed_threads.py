"""Thread scaling of mixed-family vine fitting and evaluation (issue #14).

Measures, on one machine, the wall time of
  - full structure selection with mixed ATOMS8/sink4 edges vs ATOMS8-only (d = 8, n = 5 000),
  - fitting the same mixed/ATOMS8 pair copulas on a fixed 8-d D-vine matrix,
  - mixed-vine logpdf on 100 000 held-out points,
for 1, 2, 4, 8 and 16 threads. One JSON line per measurement; ``--report`` prints medians.

Usage:
  python benchmarks/vine_mixed_threads.py --out benchmarks/results/vine_mixed_threads.jsonl
  python benchmarks/vine_mixed_threads.py --report benchmarks/results/vine_mixed_threads.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dgp import REGISTRY  # noqa: E402

import atomvine as av  # noqa: E402

D = 8
N_FIT = 5_000
N_EVAL = 100_000
THREADS = (1, 2, 4, 8, 16)
REPS = 3


def dvine_matrix(d: int) -> np.ndarray:
    M = np.zeros((d, d), dtype=np.int64)
    for e in range(d - 1):
        M[d - 1 - e, e] = e + 1
        for t in range(d - 1 - e):
            M[t, e] = e + 2 + t
    M[0, d - 1] = d
    return M


def _cpu() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/results/vine_mixed_threads.jsonl")
    ap.add_argument("--report")
    ap.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args()

    if a.report:
        report(a.report)
        return

    dgp = REGISTRY["gauss-mixture"](D)
    u_fit = av.to_pseudo_obs(dgp.sample(N_FIT, 101))
    u_eval = dgp.sample(N_EVAL, 102)
    M = dvine_matrix(D)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    meta = {
        "meta": True,
        "script": "benchmarks/vine_mixed_threads.py",
        "machine": _cpu(),
        "platform": platform.platform(),
        "cores": os.cpu_count(),
        "atomvine": av.__version__,
        "kernels": av.kernel_name(),
        "d": D,
        "n_fit": N_FIT,
        "n_eval": N_EVAL,
        "dgp": "gauss-mixture",
        "reps": a.reps,
    }
    rows: list[dict] = []

    # One mixed model for evaluation, fitted on the fixed D-vine structure.
    model = av.Vinecop.from_data(
        u_fit,
        av.FitControlsVinecop(family_set=("atoms8", "sink4"), num_threads=4),
        matrix=M,
    )
    meta["eval_families"] = model.families
    print("eval families:", model.families, flush=True)

    def record(kind: str, threads: int, rep: int, secs: float) -> None:
        row = {
            "key": f"threads|{kind}|{threads}|{rep}",
            "kind": kind,
            "threads": threads,
            "rep": rep,
            "d": D,
            "n": N_FIT if kind.startswith("fit") else N_EVAL,
            "secs": secs,
        }
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("kind", "threads", "rep", "secs")}), flush=True)

    for rep in range(a.reps):
        for t in THREADS:
            t0 = time.perf_counter()
            av.Vinecop.from_data(
                u_fit,
                av.FitControlsVinecop(family_set=("atoms8",), num_threads=t),
            )
            record("fit-selection-atoms8", t, rep, time.perf_counter() - t0)

            t0 = time.perf_counter()
            av.Vinecop.from_data(
                u_fit,
                av.FitControlsVinecop(family_set=("atoms8", "sink4"), num_threads=t),
            )
            record("fit-selection-mixed", t, rep, time.perf_counter() - t0)

            t0 = time.perf_counter()
            av.Vinecop.from_data(
                u_fit,
                av.FitControlsVinecop(family_set=("atoms8",), num_threads=t),
                matrix=M,
            )
            record("fit-fixed-atoms8", t, rep, time.perf_counter() - t0)

            t0 = time.perf_counter()
            av.Vinecop.from_data(
                u_fit,
                av.FitControlsVinecop(family_set=("atoms8", "sink4"), num_threads=t),
                matrix=M,
            )
            record("fit-fixed-mixed", t, rep, time.perf_counter() - t0)

            t0 = time.perf_counter()
            model.logpdf(u_eval, num_threads=t)
            record("logpdf-mixed", t, rep, time.perf_counter() - t0)

    with open(a.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")


def report(path: str) -> None:
    lines = [json.loads(line) for line in open(path) if line.strip()]
    meta = next(r for r in lines if r.get("meta"))
    rows = [r for r in lines if not r.get("meta")]
    print("Mixed-family thread scaling (seconds, median of replicates)")
    print(
        f"machine: {meta.get('machine')} ({meta.get('platform')}); "
        f"{meta.get('cores')} logical CPUs, d={meta.get('d')}, "
        f"n_fit={meta.get('n_fit')}, n_eval={meta.get('n_eval')}, dgp={meta.get('dgp')}"
    )
    print(f"eval model families: {meta.get('eval_families')}\n")
    kinds = [
        "fit-selection-atoms8",
        "fit-selection-mixed",
        "fit-fixed-atoms8",
        "fit-fixed-mixed",
        "logpdf-mixed",
    ]
    ths = sorted({r["threads"] for r in rows})
    print(f"{'kind':<24}" + "".join(f"{t:>10}" for t in ths))
    for kind in kinds:
        vals = []
        for t in ths:
            xs = [r["secs"] for r in rows if r["kind"] == kind and r["threads"] == t]
            vals.append(float(np.median(xs)) if xs else float("nan"))
        base = vals[0] if vals else float("nan")
        print(f"{kind:<24}" + "".join(f"{v:10.4f}" for v in vals))
        print(f"{'speedup':<24}" + "".join(f"{base / v:10.2f}x" for v in vals))


if __name__ == "__main__":
    main()
