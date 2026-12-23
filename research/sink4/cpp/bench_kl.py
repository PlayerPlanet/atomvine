"""KL divergence of sink4_cpp against the true copulas (same jobs as research/fp4/bench.py kl).

    uv run --no-sync python research/sink4_cpp/bench_kl.py [procs]

Writes results/kl_cpp.csv (per fit) and results/kl_compare.csv (group means against the
prototype's results/kl_summary.csv).  The prototype rows are sink4 (fixed penalty) and
sink4-auto; the same data pipeline, seeds and test draws (50 000 fresh points) are used.
"""

import csv
import itertools
import sys
import time
import warnings
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import atomvine as av  # noqa: E402
import sink4_cpp as S  # noqa: E402
from research.sink4.fp4 import cases  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
PROTO_SUMMARY = ROOT / "research" / "sink4" / "results" / "kl_summary.csv"
NS = [1000, 10_000]
N_TEST = 50_000
METHODS = ("sink4", "sink4-auto")


def _data(name, n, seed):
    truth = cases.benchmark_cases()[name]
    ut, lt = truth.sample_with_truth(N_TEST, 10_000 + seed)
    up = av.to_pseudo_obs(truth.sample_with_truth(n, seed + 1)[0])
    return up, ut, lt


def _kl(lt, lf):
    ok = np.isfinite(lf)
    return float(np.mean(lt[ok] - lf[ok])), int((~ok).sum())


def _job(job):
    warnings.simplefilter("ignore")
    name, n, seed = job
    up, ut, lt = _data(name, n, seed)
    rows = []
    for method in METHODS:
        t0 = time.perf_counter()
        if method == "sink4-auto":
            m = S.fit_auto(up[:, 0], up[:, 1])
        else:
            m = S.fit(up[:, 0], up[:, 1])
        secs = time.perf_counter() - t0
        lf = m.logpdf(ut[:, 0], ut[:, 1])
        kl, bad = _kl(lt, lf)
        rows.append(dict(case=name, n=n, seed=seed, method=method, kl=kl, nonfinite=bad,
                         fit_s=secs, penalty=f"{m.lam:g}/{m.q:g}", edf=m.edf,
                         iterations=m.newton_iters, sweeps=m.sinkhorn_sweeps))  # fmt: skip
    return rows


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(procs=8):
    jobs = []
    for name in cases.benchmark_cases():
        seeds = 10 if name.startswith("mixture") else 5
        jobs += list(itertools.product([name], NS, range(seeds)))
    with Pool(procs) as pool:
        rows = [r for rs in pool.map(_job, jobs, chunksize=1) for r in rs]
    _write(OUT / "kl_cpp.csv", rows)

    groups = {"parametric": [], "mixture": []}
    for name in cases.benchmark_cases():
        groups["mixture" if name.startswith("mixture") else "parametric"].append(name)

    ours = defaultdict(list)
    for r in rows:
        ours[(r["method"], r["n"], r["case"])].append(r["kl"])
    mean_ours = {k: 1e3 * float(np.mean(v)) for k, v in ours.items()}

    proto = {}
    with PROTO_SUMMARY.open() as fh:
        for r in csv.DictReader(fh):
            proto[(r["method"], int(r["n"]), r["case"])] = float(r["kl_mnats"])

    cmp_rows = []
    for method in METHODS:
        for n in NS:
            for gname, names in groups.items():
                a = float(np.mean([mean_ours[(method, n, c)] for c in names]))
                b = float(np.mean([proto[(method, n, c)] for c in names]))
                cmp_rows.append(dict(method=method, n=n, group=gname, kl_cpp_mnats=a,
                                     kl_proto_mnats=b, diff_mnats=a - b))  # fmt: skip
            for c in cases.benchmark_cases():
                cmp_rows.append(dict(method=method, n=n, group=c, kl_cpp_mnats=mean_ours[
                    (method, n, c)], kl_proto_mnats=proto[(method, n, c)],
                    diff_mnats=mean_ours[(method, n, c)] - proto[(method, n, c)]))  # fmt: skip
    _write(OUT / "kl_compare.csv", cmp_rows)

    print(f"{'method':12s}{'n':>7s}{'group':>14s}{'cpp mn':>10s}{'proto mn':>10s}{'diff':>9s}")
    for r in cmp_rows:
        print(f"{r['method']:12s}{r['n']:7d}{r['group']:>14s}{r['kl_cpp_mnats']:10.3f}"
              f"{r['kl_proto_mnats']:10.3f}{r['diff_mnats']:9.3f}")  # fmt: skip
    worst = max(abs(r["diff_mnats"]) for r in cmp_rows)
    print(f"\nmax |group mean difference| = {worst:.4f} mnats")
    return worst


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
