"""Effect of the h-function implementation on vine selection: timings, structures, likelihoods.

Run once per atomvine version, then compare:

    python benchmarks/hfunc_vine_impact.py --out out/vine_new.json
    python benchmarks/hfunc_vine_impact.py --compare out/vine_old.json out/vine_new.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dgp import REGISTRY  # noqa: E402

import atomvine as av  # noqa: E402

N_TEST = 20_000


def fit(u: np.ndarray, threads: int) -> tuple[av.Vinecop, float]:
    ctl = av.FitControlsVinecop(num_threads=threads)
    t0 = time.perf_counter()
    v = av.Vinecop.from_data(u, controls=ctl)
    return v, time.perf_counter() - t0


def run(out: str, threads: int) -> None:
    rows = []
    # Timings: d = 10, three sample sizes, best of 3.
    dgp = REGISTRY["param-vine"](10, 0)
    for n in (1_000, 10_000, 100_000):
        u = av.to_pseudo_obs(dgp.sample(n, 0))
        fit(u, threads)  # warm-up
        secs = min(fit(u, threads)[1] for _ in range(3))
        rows.append({"kind": "time", "n": n, "d": 10, "threads": threads, "fit_s": secs})
        print(rows[-1], flush=True)
    # Numerics: structure and likelihoods on a few benchmark DGPs.
    for name in ("gauss-ar1", "gauss-mixture", "param-vine"):
        for n in (1_000, 10_000):
            for seed in (0, 1):
                g = REGISTRY[name](10) if name != "param-vine" else REGISTRY[name](10, seed)
                u = av.to_pseudo_obs(g.sample(n, 2 * seed))
                ut = g.sample(N_TEST, 2 * seed + 1)
                v, _ = fit(u, threads)
                ll = v.logpdf(ut)
                rows.append(
                    {
                        "kind": "fit",
                        "dgp": name,
                        "n": n,
                        "seed": seed,
                        "edges": edge_sets(v),
                        "train_ll": v.fit_stats["train_mean_loglik"],
                        "test_ll": float(np.mean(ll[np.isfinite(ll)])),
                        "truth_ll": float(np.mean(g.logpdf(ut))),
                        "npars": int(v.npars),
                    }
                )
                print({k: rows[-1][k] for k in rows[-1] if k != "edges"}, flush=True)
    Path(out).write_text(json.dumps({"atomvine": av.__version__, "rows": rows}))


def edge_sets(v: av.Vinecop) -> list[list[list[int]]]:
    """Per tree: each edge as its sorted conditioned pair followed by its conditioning set."""
    return [
        [sorted(e["conditioned"]) + sorted(e["conditioning"]) for e in tree] for tree in v._edges
    ]


def edges(trees: list) -> list[set]:
    return [{(tuple(e[:2]), tuple(e[2:])) for e in tree} for tree in trees]


def compare(a: str, b: str) -> None:
    A, B = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    print(f"{A['atomvine']} -> {B['atomvine']}")
    for ra, rb in zip(A["rows"], B["rows"], strict=True):
        if ra["kind"] == "time":
            print(
                f"fit d={ra['d']} n={ra['n']:>6} threads={ra['threads']}: "
                f"{ra['fit_s']:.3f} s -> {rb['fit_s']:.3f} s ({rb['fit_s'] / ra['fit_s'] - 1:+.1%})"
            )
            continue
        ea, eb = edges(ra["edges"]), edges(rb["edges"])
        same = [len(x & y) for x, y in zip(ea, eb, strict=True)]
        tot = [len(x) for x in ea]
        diff = [t + 1 for t, (s, n) in enumerate(zip(same, tot, strict=True)) if s != n]
        first_diff = diff[0] if diff else None
        print(
            f"{ra['dgp']:<13} n={ra['n']:>6} seed={ra['seed']}: identical structure "
            f"{'yes' if first_diff is None else f'no (from tree {first_diff})'}, "
            f"shared edges {sum(same)}/{sum(tot)}; train ll {ra['train_ll']:.4f} -> "
            f"{rb['train_ll']:.4f}; test ll {ra['test_ll']:.4f} -> "
            f"{rb['test_ll']:.4f} ({rb['test_ll'] - ra['test_ll']:+.4f}; "
            f"truth {ra['truth_ll']:.4f})"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args.out, args.threads)


if __name__ == "__main__":
    main()
