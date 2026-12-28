"""Speed of sink4_cpp against the numpy prototype (median wall time, fixed workload).

    uv run --no-sync python research/sink4_cpp/bench_speed.py

Writes results/speed_cpp.csv with fit / fit_auto at n = 1e3, 1e4, 1e5 and pdf, logpdf,
hfunc1, hfunc2, hinv1, hinv2 on 1e5 points, one thread and all threads, plus the prototype's
numbers for reference.  Fitting cost depends on the data only through the binned counts, so
the same pseudo-observations are reused across repeats.
"""

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import atomvine as av  # noqa: E402
import sink4_cpp as S  # noqa: E402
from research.sink4.fp4 import cases, sink4  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
NS = [1_000, 10_000, 100_000]
NTHREADS = os.cpu_count() or 1


def timeit(f, reps, warmup=2):
    for _ in range(warmup):
        f()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(np.min(ts))


def main():
    warnings.simplefilter("ignore")
    name = "gaussian"
    truth = cases.benchmark_cases()[name]
    rows = []
    for n in NS:
        up = av.to_pseudo_obs(truth.sample_with_truth(n, 1)[0])
        u = np.ascontiguousarray(up[:, 0])
        v = np.ascontiguousarray(up[:, 1])
        bs = sink4.basis()
        N = bs.grid.counts(up)
        for threads in (1, NTHREADS):
            med, best = timeit(lambda: S.fit(u, v, threads=threads), 7)
            rows.append(dict(impl="sink4_cpp", n=n, function="fit", threads=threads,
                             median_s=med, min_s=best))
            med, best = timeit(lambda: S.fit_auto(u, v, threads=threads), 5, warmup=1)
            rows.append(dict(impl="sink4_cpp", n=n, function="fit_auto", threads=threads,
                             median_s=med, min_s=best))
        med, best = timeit(lambda: sink4.fit(N, bs), 5, warmup=1)
        rows.append(dict(impl="sink4_numpy", n=n, function="fit", threads=1,
                         median_s=med, min_s=best))
        med, best = timeit(lambda: sink4.fit_auto(N, bs), 3, warmup=1)
        rows.append(dict(impl="sink4_numpy", n=n, function="fit_auto", threads=1,
                         median_s=med, min_s=best))

    # evaluation on 1e5 points, from the n = 1e4 fit
    up = av.to_pseudo_obs(truth.sample_with_truth(10_000, 1)[0])
    m = S.fit(up[:, 0], up[:, 1])
    proto = sink4.fit(sink4.basis().grid.counts(up), sink4.basis())
    c = proto.copula
    rng = np.random.default_rng(0)
    u = rng.random(100_000)
    v = rng.random(100_000)
    q = rng.random(100_000)
    calls = {
        "pdf": (lambda t: m.pdf(u, v, threads=t), lambda: c.pdf(np.column_stack([u, v]))),
        "logpdf": (lambda t: m.logpdf(u, v, threads=t),
                   lambda: c.logpdf(np.column_stack([u, v]))),
        "hfunc1": (lambda t: m.hfunc1(u, v, threads=t),
                   lambda: c.hfunc1(np.column_stack([u, v]))),
        "hfunc2": (lambda t: m.hfunc2(u, v, threads=t),
                   lambda: c.hfunc2(np.column_stack([u, v])),),
        "hinv1": (lambda t: m.hinv1(u, q, threads=t),
                  lambda: c.hinv1(np.column_stack([u, q]))),
        "hinv2": (lambda t: m.hinv2(q, v, threads=t),
                  lambda: c.hinv2(np.column_stack([q, v]))),
    }
    for fn, (fast, slow) in calls.items():
        for threads in (1, NTHREADS):
            med, best = timeit(lambda: fast(threads), 7)
            rows.append(dict(impl="sink4_cpp", n=100_000, function=fn, threads=threads,
                             median_s=med, min_s=best))
        med, best = timeit(slow, 3)
        rows.append(dict(impl="sink4_numpy", n=100_000, function=fn, threads=1,
                         median_s=med, min_s=best))

    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["impl", "n", "function", "threads", "median_s", "min_s"]
    with (OUT / "speed_cpp.csv").open("w", newline="") as fh:
        import csv

        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print(f"{'impl':12s}{'n':>8s}{'function':>9s}{'thr':>5s}{'median ms':>12s}{'min ms':>10s}")
    for r in rows:
        print(f"{r['impl']:12s}{r['n']:8d}{r['function']:>9s}{r['threads']:5d}"
              f"{1e3 * r['median_s']:12.3f}{1e3 * r['min_s']:10.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
