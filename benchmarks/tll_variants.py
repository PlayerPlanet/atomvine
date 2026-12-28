"""Fit and evaluate every pyvinecopulib TLL variant and record timings/accuracy.

This is a small standalone check for comparing a patched pyvinecopulib/vinecopulib
build (for example vinecopulib PR #816) against stock pyvinecopulib 1.0.1.  It
covers the constant, linear and quadratic fits and the 15/30/60 interpolation
grids, records fit/evaluation timings and KL against the known copula, and
checks that pdf/cdf/h-functions are finite.

    python benchmarks/tll_variants.py --out benchmarks/results/tll_variants_stock.jsonl \
        --label stock-1.0.1
    python benchmarks/tll_variants.py --out benchmarks/results/tll_variants_pr816.jsonl \
        --label pr816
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
import pyvinecopulib as pv  # noqa: E402

import atomvine as av  # noqa: E402

#: name -> (nonparametric_method, nonparametric_grid_size)
VARIANTS = {
    "tll-constant": ("constant", 30),
    "tll-linear": ("linear", 30),
    "tll-quadratic": ("quadratic", 30),
    "tll-constant-g15": ("constant", 15),
    "tll-quadratic-g15": ("quadratic", 15),
    "tll-constant-g60": ("constant", 60),
    "tll-quadratic-g60": ("quadratic", 60),
}

PAIR_CASES = {
    "gaussian": lambda: pv.Bicop(
        family=pv.BicopFamily.gaussian, parameters=np.array([[0.5]])
    ),
    "clayton": lambda: pv.Bicop(
        family=pv.BicopFamily.clayton, parameters=np.array([[3.0]])
    ),
}


def machine(label: str | None) -> dict:
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        loadavg = list(os.getloadavg())
    except OSError:
        loadavg = None
    return {
        "host": platform.node(),
        "cpu": cpu,
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "atomvine": av.__version__,
        "pyvinecopulib": pv.__version__,
        "pyvinecopulib_file": getattr(pv, "__file__", None),
        "label": label,
        "loadavg_start": loadavg,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label", default=None)
    ap.add_argument(
        "--ns",
        default="500,2000,10000,100000",
        help="comma-separated sample sizes",
    )
    ap.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help="comma-separated TLL variants",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-test", type=int, default=20_000)
    a = ap.parse_args()

    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants: {unknown}")
    ns = [int(x) for x in a.ns.split(",")]

    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"meta": True, **machine(a.label)}
    with a.out.open("w") as f:
        f.write(json.dumps(meta) + "\n")
        for name, make in PAIR_CASES.items():
            truth = make()
            for n in ns:
                u = truth.sample(n, seeds=[a.seed + 1])
                u = av.to_pseudo_obs(u)
                ut = truth.sample(a.n_test, seeds=[10_000 + a.seed])
                lt = np.log(truth.pdf(ut))
                for vname in variants:
                    meth, grid = VARIANTS[vname]
                    controls = pv.FitControlsBicop(
                        family_set=[pv.BicopFamily.tll],
                        nonparametric_method=meth,
                        nonparametric_grid_size=grid,
                    )
                    t0 = time.perf_counter()
                    model = pv.Bicop.from_data(u, controls=controls)
                    fit_s = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    pdf = model.pdf(ut)
                    cdf = model.cdf(ut)
                    h1 = model.hfunc1(ut)
                    h2 = model.hfunc2(ut)
                    eval_s = time.perf_counter() - t0
                    with np.errstate(divide="ignore", invalid="ignore"):
                        lf = np.log(np.maximum(pdf, 1e-300))
                    row = {
                        "key": f"{name}|{n}|{vname}|{a.seed}",
                        "case": name,
                        "n": n,
                        "seed": a.seed,
                        "variant": vname,
                        "method": meth,
                        "grid_size": grid,
                        "fit_s": fit_s,
                        "eval_s": eval_s,
                        "kl": float(np.mean(lt - lf)),
                        "npars": float(model.npars),
                        "pdf_finite": bool(np.isfinite(pdf).all()),
                        "cdf_finite": bool(np.isfinite(cdf).all()),
                        "hfunc1_finite": bool(np.isfinite(h1).all()),
                        "hfunc2_finite": bool(np.isfinite(h2).all()),
                    }
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
