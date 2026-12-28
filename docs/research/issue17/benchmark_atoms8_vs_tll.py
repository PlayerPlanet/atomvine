#!/usr/bin/env python3
"""ATOMS8 vs TLL benchmark inside pyvinecopulib under identical overhead.

Both families are fitted and evaluated through the same pyvinecopulib Bicop
class, on the same fixed data, with the same controls/thread count and the same
Python call boundary.  Reports fit time and warm/cold evaluation times.

    python docs/research/issue17/benchmark_atoms8_vs_tll.py --output bench_results.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm, t as student_t


def make_data(name: str, n: int) -> np.ndarray:
    rng = np.random.default_rng(123)
    z = rng.standard_normal((n, 2))
    if name == "gaussian":
        rho = 0.6
        z = np.column_stack([z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]])
        return norm.cdf(z)
    if name == "student_t4":
        rho = 0.6
        zg = np.column_stack([z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]])
        df = 4.0
        chi = rng.chisquare(df, size=n)
        return student_t.cdf(zg * np.sqrt(df / chi)[:, None], df)
    if name == "clayton":
        theta = 2.0
        v1 = rng.uniform(1e-4, 1 - 1e-4, size=n)
        v2 = rng.uniform(1e-4, 1 - 1e-4, size=n)
        u2 = (1.0 + v1 ** (-theta) * (v2 ** (-theta / (1 + theta)) - 1.0)) ** (
            -1.0 / theta
        )
        return np.column_stack([v1, u2])
    raise ValueError(name)


def bench(fn, repeats: int) -> dict[str, float]:
    times = []
    value = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        value = fn()
        times.append(time.perf_counter() - t0)
    arr = np.asarray(times)
    return {
        "median_s": float(np.median(arr)),
        "min_s": float(arr.min()),
        "mean_s": float(arr.mean()),
        "runs_s": [float(x) for x in arr],
        "value": value,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--n-eval", type=int, default=20000)
    parser.add_argument("--fit-repeats", type=int, default=3)
    parser.add_argument("--eval-repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    import pyvinecopulib as pv

    rng_eval = np.random.default_rng(55)
    eval_u = rng_eval.uniform(0.01, 0.99, size=(args.n_eval, 2))
    datasets = ["gaussian", "student_t4", "clayton"]
    families = {
        "atoms8": pv.FitControlsBicop(family_set=[pv.families.atoms8], num_threads=1),
        "tll": pv.FitControlsBicop(family_set=[pv.families.tll], num_threads=1),
    }

    out: dict[str, object] = {
        "n": args.n,
        "n_eval": args.n_eval,
        "fit_repeats": args.fit_repeats,
        "eval_repeats": args.eval_repeats,
        "datasets": {},
    }

    for ds in datasets:
        u = make_data(ds, args.n)
        ds_out: dict[str, object] = {}
        for fam_name, controls in families.items():
            fit_rec = bench(
                lambda: pv.Bicop.from_data(u, controls), args.fit_repeats
            )
            cop = pv.Bicop.from_data(u, controls)
            ll_fit = float(cop.loglik())
            npars = float(cop.npars)
            fam_out: dict[str, object] = {
                "fit": {k: v for k, v in fit_rec.items() if k != "value"},
                "npars": npars,
                "loglik_fit": ll_fit,
                "loglik_data": float(cop.loglik(u)),
                "aic_fit": float(-2.0 * ll_fit + 2.0 * npars),
                "bic_fit": float(-2.0 * ll_fit + np.log(args.n) * npars),
                "evaluation": {},
            }
            for method in ("pdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2"):
                fn = getattr(cop, method)
                # Warm first call (for ATOMS8 this builds the lazy h-tables /
                # one-time shared grid before the timed warm runs).  The cold
                # column below refits a fresh copula so it includes fit plus
                # any first-use table construction.
                fn(eval_u)
                warm = bench(lambda: fn(eval_u), args.eval_repeats)
                cold_cop = pv.Bicop.from_data(u, controls)
                t0 = time.perf_counter()
                first = getattr(cold_cop, method)(eval_u)
                cold = time.perf_counter() - t0
                fam_out["evaluation"][method] = {
                    "refit_plus_first_call_s": float(cold),
                    "warm_median_s": warm["median_s"],
                    "warm_min_s": warm["min_s"],
                    "warm_runs_s": warm["runs_s"],
                    "checksum": float(np.asarray(first).sum()),
                }
            ds_out[fam_name] = fam_out
        out["datasets"][ds] = ds_out

    # Speed ratios (TLL / ATOMS8; >1 means ATOMS8 faster).
    for ds, ds_out in out["datasets"].items():
        ratios = {
            "fit": ds_out["tll"]["fit"]["median_s"]
            / ds_out["atoms8"]["fit"]["median_s"]
        }
        ratios_min = {
            "fit": ds_out["tll"]["fit"]["min_s"]
            / ds_out["atoms8"]["fit"]["min_s"]
        }
        for method in ("pdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2"):
            ratios[method] = (
                ds_out["tll"]["evaluation"][method]["warm_median_s"]
                / ds_out["atoms8"]["evaluation"][method]["warm_median_s"]
            )
            ratios_min[method] = (
                ds_out["tll"]["evaluation"][method]["warm_min_s"]
                / ds_out["atoms8"]["evaluation"][method]["warm_min_s"]
            )
        ds_out["speedup_tll_over_atoms8"] = ratios
        ds_out["speedup_tll_over_atoms8_min"] = ratios_min

    text = json.dumps(out, indent=2)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
