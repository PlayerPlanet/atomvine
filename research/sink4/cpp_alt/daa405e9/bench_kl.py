"""KL benchmark: reproduce research/fp4/bench.py's `kl` for sink4 / sink4-auto, with the C++
module substituted, and compare group means to research/fp4/results/kl_summary.csv.

    python bench_kl.py            # writes results/kl_cpp.csv, results/kl_cpp_summary.csv
"""

import csv
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import sink4_cpp as s
from research.sink4.fp4 import cases

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
N_TEST = 50_000
NS = [1000, 10_000]
METHODS = ("sink4", "sink4-auto")


def to_pseudo_obs(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[0]
    ranks = np.argsort(np.argsort(x, axis=0, kind="stable"), axis=0, kind="stable")
    return (ranks + 1.0) / (n + 1.0)


def _data(name, n, seed):
    truth = cases.benchmark_cases()[name]
    ut, lt = truth.sample_with_truth(N_TEST, 10_000 + seed)
    up = to_pseudo_obs(truth.sample_with_truth(n, seed + 1)[0])
    return up, ut, lt


def _kl(lt, lf):
    ok = np.isfinite(lf)
    return float(np.mean(lt[ok] - lf[ok])), int((~ok).sum())


def job(name, n, seed):
    warnings.simplefilter("ignore")
    up, ut, lt = _data(name, n, seed)
    rows = []
    for method in METHODS:
        if method == "sink4-auto":
            m = s.fit_auto(up[:, 0], up[:, 1])
        else:
            m = s.fit(up[:, 0], up[:, 1])
        lf = m.logpdf(ut[:, 0], ut[:, 1])
        kl, bad = _kl(lt, lf)
        rows.append(dict(case=name, n=n, seed=seed, method=method, kl=kl, nonfinite=bad,
                         penalty=f"{m.lam:g}/{m.q:g}", iters=m.newton_iters))
    return rows


def main():
    jobs = []
    for name in cases.benchmark_cases():
        seeds = 10 if name.startswith("mixture") else 5
        jobs += [(name, n, seed) for n in NS for seed in range(seeds)]
    rows = []
    for j in jobs:
        rows += job(*j)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["case", "n", "seed", "method", "kl", "nonfinite", "penalty", "iters"]
    with (OUT / "kl_cpp.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    cell = defaultdict(list)
    for r in rows:
        cell[(r["case"], r["n"], r["method"])].append(r["kl"])
    summ = []
    for (case, n, m), v in cell.items():
        summ.append(dict(case=case, n=n, method=m, kl_mnats=1e3 * np.mean(v)))
    with (OUT / "kl_cpp_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "n", "method", "kl_mnats"])
        w.writeheader()
        w.writerows(summ)

    # compare to the prototype summary
    ref = {}
    ref_path = HERE.parents[1] / "results" / "kl_summary.csv"
    if ref_path.exists():
        with ref_path.open() as fh:
            for r in csv.DictReader(fh):
                ref[(r["case"], int(r["n"]), r["method"])] = float(r["kl_mnats"])
    got = {(r["case"], r["n"], r["method"]): r["kl_mnats"] for r in summ}
    worst = 0.0
    print(f"{'case':14s}{'n':>6s}{'method':12s}{'cpp':>10s}{'proto':>10s}{'diff':>9s}")
    for (case, n, m), v in sorted(got.items()):
        pv = ref.get((case, n, m), float("nan"))
        d = v - pv
        worst = max(worst, abs(d))
        print(f"{case:14s}{n:6d}{m:12s}{v:10.3f}{pv:10.3f}{d:9.4f}")
    print(f"\nmax |group mean KL - prototype| = {worst:.4f} mnats (must be < 0.05)")


if __name__ == "__main__":
    main()
