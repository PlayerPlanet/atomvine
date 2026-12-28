"""Random-search structure learning benchmark: uniform search with a model confidence set.

Compares `av.select_structure` (hold-out random search, optional Dissmann candidate, DA-MCS)
against a single Dissmann fit on synthetic copula data from `benchmarks/dgp.py`. Reports wall
times, held-out log-likelihood on an untouched test set, MCS size and how often Dissmann is in
the MCS. Results are appended as JSON lines and resumable; use --report to print tables.

Usage:
  python benchmarks/structure_search.py --quick --threads 4 --out benchmarks/out/search.jsonl
  python benchmarks/structure_search.py --threads 4 --out benchmarks/out/search.jsonl
  python benchmarks/structure_search.py --report benchmarks/results/structure_search.jsonl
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

# (d, n, M) configurations. The full grid covers three dimensions and two sample sizes and
# includes an M-scaling pair at d = 10, n = 10^4.
QUICK_CONFIGS = [(5, 1_000, 10), (10, 1_000, 10)]
FULL_CONFIGS = [
    (5, 1_000, 20),
    (10, 1_000, 20),
    (10, 1_000, 50),
    (10, 10_000, 20),
    (10, 10_000, 50),
    (20, 1_000, 10),
    (20, 10_000, 10),
]


def machine() -> dict:
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "host": platform.node(),
        "cpu": cpu,
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "atomvine": av.__version__,
        "kernels": av.kernel_name(),
    }


def _finite_mean(x: np.ndarray) -> tuple[float, int]:
    ok = np.isfinite(x)
    return float(np.mean(x[ok])) if np.any(ok) else float("nan"), int((~ok).sum())


def run(out: str, args) -> None:
    quick = args.quick
    configs = QUICK_CONFIGS if quick else FULL_CONFIGS
    if args.configs:
        configs = []
        for item in args.configs.split(","):
            d, n, M = (int(x) for x in item.split(":"))
            configs.append((d, n, M))
    dgps = [x.strip() for x in args.dgps.split(",") if x.strip()]
    for name in dgps:
        if name not in REGISTRY:
            raise ValueError(f"unknown dgp {name!r}; choose from {', '.join(REGISTRY)}")
    seeds = range(args.seeds)
    n_test = args.n_test if args.n_test else (5_000 if quick else 20_000)
    threads = int(args.threads)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                pass
    meta = machine()
    print("machine:", json.dumps(meta), flush=True)
    with out_path.open("a") as f:
        for dgp_name in dgps:
            for seed in seeds:
                # Test data and the true log-density are shared by all configs for a seed.
                dgp_cache: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
                u_cache: dict[int, np.ndarray] = {}
                for d, n, M in configs:
                    if d not in dgp_cache:
                        dgp = (
                            REGISTRY[dgp_name](d)
                            if dgp_name != "param-vine"
                            else REGISTRY[dgp_name](d, seed)
                        )
                        u_test = dgp.sample(n_test, 2 * seed + 1)
                        truth_ll = float(np.mean(dgp.logpdf(u_test)))
                        dgp_cache[d] = (u_test, dgp.logpdf(u_test), truth_ll)
                    u_test, _, truth_ll = dgp_cache[d]
                    if (d, n) not in u_cache:
                        dgp = (
                            REGISTRY[dgp_name](d)
                            if dgp_name != "param-vine"
                            else REGISTRY[dgp_name](d, seed)
                        )
                        u_cache[(d, n)] = dgp.sample(n, 2 * seed)
                    u = u_cache[(d, n)]
                    key = (
                        f"search|{dgp_name}|{d}|{n}|{M}|{seed}|{threads}|"
                        f"{int(args.include_dissmann)}|{args.trunc_lvl}|{int(args.refit)}"
                    )
                    if key in done:
                        continue
                    ctl = av.FitControlsVinecop(
                        num_threads=threads,
                        trunc_lvl=None if args.trunc_lvl is None else int(args.trunc_lvl),
                    )
                    t0 = time.perf_counter()
                    diss = av.Vinecop.from_data(u, controls=ctl)
                    dissmann_fit_s = time.perf_counter() - t0
                    diss_lp = diss.logpdf(u_test)
                    diss_ll, diss_bad = _finite_mean(diss_lp)
                    t0 = time.perf_counter()
                    res = av.select_structure(
                        u,
                        n_structures=M,
                        sampler=args.sampler,
                        holdout=args.holdout,
                        mcs_alpha=None if args.mcs_alpha is None else float(args.mcs_alpha),
                        include_dissmann=bool(args.include_dissmann),
                        trunc_lvl=None if args.trunc_lvl is None else int(args.trunc_lvl),
                        refit=bool(args.refit),
                        controls=ctl,
                        seed=seed,
                    )
                    search_s = time.perf_counter() - t0
                    best_lp = res.best.logpdf(u_test)
                    best_ll, best_bad = _finite_mean(best_lp)
                    mcs = res.mcs
                    rec = {
                        "key": key,
                        "suite": "structure_search",
                        "dgp": dgp_name,
                        "d": d,
                        "n": n,
                        "M": M,
                        "seed": seed,
                        "threads": threads,
                        "holdout": float(args.holdout),
                        "mcs_alpha": None if args.mcs_alpha is None else float(args.mcs_alpha),
                        "sampler": args.sampler,
                        "include_dissmann": bool(args.include_dissmann),
                        "trunc_lvl": None if args.trunc_lvl is None else int(args.trunc_lvl),
                        "refit": bool(args.refit),
                        "n_candidates": len(res.structures),
                        "n_test": int(n_test),
                        "search_s": search_s,
                        "dissmann_fit_s": dissmann_fit_s,
                        "best_test_ll": best_ll,
                        "dissmann_test_ll": diss_ll,
                        "best_test_nll": -best_ll,
                        "dissmann_test_nll": -diss_ll,
                        "truth_ll": truth_ll,
                        "gap_best": truth_ll - best_ll,
                        "gap_dissmann": truth_ll - diss_ll,
                        "best_index": int(res.best_index),
                        "best_is_dissmann": bool(args.include_dissmann and res.best_index == 0),
                        "mcs_size": None if mcs is None else int(len(mcs)),
                        "dissmann_in_mcs": bool(res.dissmann_in_mcs),
                        "validation_nll_best": float(res.losses[:, res.best_index].mean()),
                        "nonfinite_best": best_bad,
                        "nonfinite_dissmann": diss_bad,
                        "machine": meta,
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    done.add(key)
                    print(
                        f"{key}: search={search_s:.2f}s diss={dissmann_fit_s:.2f}s "
                        f"gap_best={rec['gap_best']:.4f} gap_diss={rec['gap_dissmann']:.4f} "
                        f"mcs={rec['mcs_size']} diss_in={rec['dissmann_in_mcs']}",
                        flush=True,
                    )


def report(paths: list[str]) -> None:
    rows = []
    for path in paths:
        with open(path) as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    if not rows:
        print("no rows")
        return

    def med(key: str, sel: list[dict]):
        vals = [r[key] for r in sel if r.get(key) is not None]
        return float(np.median(vals)) if vals else float("nan")

    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        k = (
            r["dgp"],
            r["d"],
            r["n"],
            r["M"],
            r["threads"],
            r.get("trunc_lvl"),
            r.get("include_dissmann", True),
            r.get("refit", True),
        )
        groups.setdefault(k, []).append(r)

    print("\nRandom-search structure learning: median over seeds (per-row seeds)\n")
    hdr = (
        f"{'dgp':<13}{'d':>3}{'n':>7}{'M':>4}{'thr':>4} "
        f"{'search_s':>9}{'diss_s':>9}{'gap_best':>9}{'gap_diss':>9} "
        f"{'nll_gain':>9}{'mcs':>5}{'dissMCS':>8}{'bestDiss':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for k in sorted(groups, key=lambda x: (x[0], x[1], x[2], x[3], x[4], str(x[5]))):
        g = groups[k]
        dgp, d, n, M, thr, trunc, inc, refit = k
        tag = dgp if trunc is None else f"{dgp}/t{trunc}"
        if not inc:
            tag += "/noD"
        if not refit:
            tag += "/noR"
        gain = med("gap_dissmann", g) - med("gap_best", g)
        print(
            f"{tag:<13}{d:>3}{n:>7}{M:>4}{thr:>4} "
            f"{med('search_s', g):>9.3f}{med('dissmann_fit_s', g):>9.3f}"
            f"{med('gap_best', g):>9.4f}{med('gap_dissmann', g):>9.4f}"
            f"{gain:>9.4f}{med('mcs_size', g):>5.1f}"
            f"{np.mean([r['dissmann_in_mcs'] for r in g]):>8.2f}"
            f"{np.mean([r['best_is_dissmann'] for r in g]):>9.2f}"
        )
    print("\nsearch_s is the full select_structure call (split + fitting + validation) at the")
    print("given threads; diss_s is one Dissmann from_data fit on all n rows. gap_* are")
    print(
        "mean test NLL minus true NLL (gap = truth_ll - test_ll); nll_gain = gap_diss - gap_best."
    )
    if any(r["mcs_size"] is None for r in rows):
        print("(mcs = - for rows with mcs_alpha=None)")
    # Dedicated thread-scaling view: rows differing only in threads.
    by_case: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["dgp"], r["d"], r["n"], r["M"], r.get("trunc_lvl"))
        by_case.setdefault(key, []).append(r)
    for key, g in by_case.items():
        th = sorted({r["threads"] for r in g})
        if len(th) > 1:
            print(f"\nThread scaling for {key}:")
            for t in th:
                sub = [r for r in g if r["threads"] == t]
                print(
                    f"  threads={t:>2}: search_s median={med('search_s', sub):.3f} (n={len(sub)})"
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="benchmarks/out/structure_search.jsonl")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--configs", help="comma-separated d:n:M overrides")
    ap.add_argument("--dgps", default="gauss-ar1,gauss-mixture")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--n-test", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--holdout", type=float, default=0.25)
    ap.add_argument("--mcs-alpha", type=float, default=0.05)
    ap.add_argument("--include-dissmann", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--refit", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--trunc-lvl", type=int, default=None)
    ap.add_argument("--sampler", default="uniform")
    ap.add_argument("--report", nargs="+")
    args = ap.parse_args()
    if args.report:
        report(args.report)
    else:
        run(args.out, args)
