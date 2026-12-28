"""Core ATOMS8 microbenchmarks: pair fits, h-tables, pair evaluation, vine selection.

The same script runs under an old and a new atomvine wheel/venv; results are JSON so that
before/after tables can be rendered from matching machine settings.  Timings use process CPU
time for the single-threaded pair fits/builds/evals (robust to shared-host scheduling) and wall
time for multi-threaded vine selection.  Load averages are recorded in the metadata.

Examples:
  python benchmarks/core_opt.py --out benchmarks/results/core_opt_baseline.json \\
      --threads 4 --vine-reps 2
  python benchmarks/core_opt.py --out benchmarks/results/core_opt_optimized.json \\
      --threads 4 --vine-reps 2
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
from scipy import stats

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dgp import REGISTRY  # noqa: E402

import atomvine as av  # noqa: E402


def loadavg():
    try:
        return list(os.getloadavg())
    except OSError:
        return None


def pseudo(u):
    return av.to_pseudo_obs(u)


def clayton(n, th, seed):
    rng = np.random.default_rng(seed)
    u1, w = rng.random(n), rng.random(n)
    u2 = (u1 ** (-th) * (w ** (-th / (1 + th)) - 1) + 1) ** (-1 / th)
    return np.column_stack([u1, u2])


def gumbel(n, th, seed):
    rng = np.random.default_rng(seed)
    a = 1.0 / th
    rng_u, rng_w = rng.uniform(0, np.pi, n), rng.exponential(size=n)
    s = (np.sin(a * rng_u) / np.sin(rng_u) ** (1 / a)) * (np.sin((1 - a) * rng_u) / rng_w) ** (
        (1 - a) / a
    )
    e = rng.exponential(size=(n, 2))
    return np.exp(-((e / s[:, None]) ** a))


def gaussian(n, rho, seed):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    return stats.norm.cdf(z)


def t3(n, rho, seed):
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky([[1, rho], [rho, 1]])
    x = (rng.standard_normal((n, 2)) @ chol.T) / np.sqrt(rng.chisquare(3, (n, 1)) / 3)
    return stats.t.cdf(x, 3)


PAIRS = {
    "clayton": lambda n: clayton(n, 3.0, 1),
    "gumbel": lambda n: gumbel(n, 2.5, 3),
    "gaussian": lambda n: gaussian(n, 0.6, 6),
    "t3": lambda n: t3(n, 0.7, 0),
}


def med_time(fn, reps, warm=1, cpu=True):
    timer = time.process_time if cpu else time.perf_counter
    for _ in range(warm):
        fn()
    vals = []
    for _ in range(reps):
        t0 = timer()
        fn()
        vals.append(timer() - t0)
    return float(np.median(vals)), float(np.min(vals))


def bench_pairs(ns, pairs, reps):
    out = {}
    # Warm the shared model grid with a tiny fit outside every timed region.
    av.Bicop.from_data(pseudo(PAIRS[pairs[0]](128)))
    for name in pairs:
        out[name] = {}
        for n in ns:
            u = np.ascontiguousarray(pseudo(PAIRS[name](n)))
            fit_s, fit_min = med_time(lambda u=u: av.Bicop.from_data(u), reps, cpu=True)
            b = av.Bicop.from_data(u)
            par, ln = b.parameters.copy(), float(b.log_normalizer)
            one = np.array([[0.5, 0.5]])
            # Table builds use the worker pool, so measure wall time (min over reps).
            m, m_min = med_time(
                lambda par=par, ln=ln, one=one: av.Bicop(par, ln).hfunc1(one),
                max(3, reps // 2),
                cpu=False,
            )

            # Both directions: hfunc1 builds one direction (lazily), then hfunc2 the other.
            def build_both(par=par, ln=ln, one=one):
                bb = av.Bicop(par, ln)
                bb.hfunc1(one)
                bb.hfunc2(one)

            both_s, both_min = med_time(build_both, max(3, reps // 2), cpu=False)
            # Point evaluation, 100k uniform points (warm tables and one warm call per op).
            mpts = 100_000
            rng = np.random.default_rng(42)
            pts = np.ascontiguousarray(rng.random((mpts, 2)))
            b.hfunc1(pts[:1])
            b.hfunc2(pts[:1])
            b.cdf(pts[:1])
            evals = {}
            for op in ("logpdf", "hfunc1", "hfunc2", "hinv1", "hinv2", "cdf"):
                fn = getattr(b, op)
                sec, _ = med_time(lambda fn=fn, pts=pts: fn(pts), 3, warm=1, cpu=True)
                evals[op + "_ns"] = 1e9 * sec / mpts
            out[name][str(n)] = {
                "fit_s": fit_s,
                "fit_min_s": fit_min,
                "iters": int(b.fit_iterations),
                "table_dir1_s": m,
                "table_dir1_min_s": m_min,
                "table_both_s": both_s,
                "table_both_min_s": both_min,
                "eval": evals,
                "mean_logpdf_fit": float(np.mean(b.logpdf(u))),
                "params": par.tolist(),
                "log_normalizer": ln,
            }
            print(
                f"pair {name:<8} n={n:<6} fit={1e3 * fit_s:6.2f}ms iters={b.fit_iterations:2d} "
                f"table(d1/both)={1e3 * m:5.2f}/{1e3 * both_s:5.2f}ms "
                f"logpdf={evals['logpdf_ns']:5.1f}ns h1={evals['hfunc1_ns']:4.1f}ns "
                f"hinv1={evals['hinv1_ns']:4.1f}ns cdf={evals['cdf_ns']:5.1f}ns",
                flush=True,
            )
    return out


def bench_vines(dims, ns, threads, reps):
    out = {}
    for d in dims:
        dgp = REGISTRY["gauss-ar1"](d)
        for n in ns:
            u = np.ascontiguousarray(pseudo(dgp.sample(n, 0)))
            ctl = av.FitControlsVinecop(num_threads=threads)
            # One warm fit per (d, n) builds shared grids/statics; timed reps follow.
            av.Vinecop.from_data(u, controls=ctl)
            vals = []
            m = min(n, 2000)
            for _ in range(reps):
                t0 = time.perf_counter()
                v = av.Vinecop.from_data(u, controls=ctl)
                vals.append(time.perf_counter() - t0)
            fit_s = float(np.median(vals))
            st = v.fit_stats
            out[f"d{d}_n{n}"] = {
                "fit_s": fit_s,
                "fit_min_s": float(np.min(vals)),
                "candidate_fits": int(st["candidate_fits"]),
                "newton_iterations": int(st["newton_iterations"]),
                "train_mean_loglik": float(st["train_mean_loglik"]),
                "eval_mean_logpdf": float(np.mean(v.logpdf(u[:m], num_threads=threads))),
                "matrix": v.matrix.tolist(),
            }
            print(
                f"vine d={d:<2} n={n:<6} t={threads} fit={1e3 * fit_s:8.2f}ms "
                f"fits={st['candidate_fits']:3d} iters={st['newton_iterations']:4d} "
                f"ll={st['train_mean_loglik']:.6f}",
                flush=True,
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--pairs", default="clayton,gumbel,gaussian,t3")
    ap.add_argument("--pair-ns", default="500,2000,10000,100000")
    ap.add_argument("--dims", default="5,10,20")
    ap.add_argument("--vine-ns", default="1000,10000,100000")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pair-reps", type=int, default=5)
    ap.add_argument("--vine-reps", type=int, default=2)
    ap.add_argument("--skip-pairs", action="store_true")
    ap.add_argument("--skip-vines", action="store_true")
    args = ap.parse_args()
    res = {
        "meta": {
            "host": platform.node(),
            "cpu": platform.processor(),
            "cores": os.cpu_count(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "atomvine": av.__version__,
            "kernels": av.kernel_name(),
            "threads": args.threads,
            "loadavg_start": loadavg(),
        }
    }
    if not args.skip_pairs:
        ns = [int(x) for x in args.pair_ns.split(",")]
        pairs = [x.strip() for x in args.pairs.split(",") if x.strip()]
        res["pairs"] = bench_pairs(ns, pairs, args.pair_reps)
    if not args.skip_vines:
        dims = [int(x) for x in args.dims.split(",")]
        vns = [int(x) for x in args.vine_ns.split(",")]
        res["vines"] = bench_vines(dims, vns, args.threads, args.vine_reps)
    res["meta"]["loadavg_end"] = loadavg()
    text = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
