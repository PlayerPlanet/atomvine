"""Standard-suite mixed-family comparison (issue #14).

Runs the standard DGPs of ``benchmarks/dgp.py`` (Gaussian AR(1), Gaussian mixture, random
parametric R-vine) with full Dissmann structure selection, for atomvine ATOMS8-only vines,
mixed ATOMS8/sink4 vines (per-edge AIC and BIC), pyvinecopulib TLL and parametric (itau)
vines. Every method runs on one thread; replicates run in parallel processes.

Metrics: fit time, mean held-out log-likelihood on ``N_TEST`` draws and the KL gap to the
true DGP log-density (truth - fitted, millinats per observation; lower is better), plus the
pair-copula families chosen per vine.

Usage:
  python benchmarks/vine_standard.py --out benchmarks/results/vine_standard_mixed.jsonl
  python benchmarks/vine_standard.py --report benchmarks/results/vine_standard_mixed.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

import atomvine as av  # noqa: E402

try:
    import pyvinecopulib as pv
except ImportError:  # the atomvine methods still run
    pv = None

N_TEST = 20_000
METHODS = ["atoms8", "mixed-aic", "mixed-bic", "tll", "par-itau"]
ALL_METHODS = METHODS + ["sink4"]
DGPS = ["gauss-ar1", "gauss-mixture", "param-vine"]


def _dgp(name: str, d: int, seed: int):
    from dgp import REGISTRY

    return REGISTRY[name](d) if name != "param-vine" else REGISTRY[name](d, seed)


def fit(method: str, up: np.ndarray):
    if method in ("atoms8", "mixed-aic", "mixed-bic", "sink4"):
        fams = {
            "atoms8": ("atoms8",),
            "sink4": ("sink4",),
            "mixed-aic": ("atoms8", "sink4"),
            "mixed-bic": ("atoms8", "sink4"),
        }[method]
        crit = "bic" if method == "mixed-bic" else "aic"
        ctl = av.FitControlsVinecop(family_set=fams, selection_criterion=crit, num_threads=1)
        return av.Vinecop.from_data(up, ctl)
    if pv is None:
        raise RuntimeError("pyvinecopulib not installed")
    if method == "tll":
        ctl = pv.FitControlsVinecop(
            family_set=[pv.BicopFamily.tll, pv.BicopFamily.indep], num_threads=1
        )
    elif method == "par-itau":
        fams = [f for f in pv.families.parametric if f != pv.BicopFamily.tawn]
        ctl = pv.FitControlsVinecop(family_set=fams, parametric_method="itau", num_threads=1)
    else:
        raise ValueError(method)
    return pv.Vinecop.from_data(np.asfortranarray(up), ctl)


def logdens(model, u: np.ndarray) -> np.ndarray:
    if isinstance(model, av.Vinecop):
        return model.logpdf(u, num_threads=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.maximum(model.pdf(np.asfortranarray(u), num_threads=1), 1e-300))


def describe(model, d: int) -> dict:
    if isinstance(model, av.Vinecop):
        fams = sum(model.families, [])
        return {f: fams.count(f) for f in ("atoms8", "sink4", "indep")}
    fams = [str(model.get_family(t, e)) for t in range(d - 1) for e in range(d - 1 - t)]
    out = {}
    for f in sorted(set(fams)):
        out[f.split(".")[-1]] = fams.count(f)
    return out


def job(args):
    name, d, n, seed, n_test, methods = args
    dgp = _dgp(name, d, seed)
    u_train = dgp.sample(n, 2 * seed)
    u_test = dgp.sample(n_test, 2 * seed + 1)
    truth = float(np.mean(dgp.logpdf(u_test)))
    up = av.to_pseudo_obs(u_train)
    recs = []
    for method in methods:
        key = f"vine-std|{name}|{d}|{n}|{seed}|{method}"
        t0 = time.perf_counter()
        try:
            model = fit(method, up)
            secs = time.perf_counter() - t0
            lf = logdens(model, u_test)
            ok = np.isfinite(lf)
            test_ll = float(np.mean(lf[ok]))
            rec = {
                "key": key,
                "dgp": name,
                "d": d,
                "n": n,
                "seed": seed,
                "method": method,
                "truth_ll": truth,
                "test_ll": test_ll,
                "kl": truth - test_ll,
                "fit_s": secs,
                "nonfinite": int((~ok).sum()),
                "families": describe(model, d),
                "npars": float(model.npars),
            }
        except Exception as e:  # record and keep going
            rec = {
                "key": key,
                "dgp": name,
                "d": d,
                "n": n,
                "seed": seed,
                "method": method,
                "error": f"{type(e).__name__}: {e}",
            }
        recs.append(rec)
    return recs


def _cpu() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def plan(quick: bool):
    out = []
    if quick:
        for name in DGPS:
            out.append((name, 5, 1000, 0))
        return out
    for name in DGPS:
        out += [(name, 5, 1000, s) for s in range(3)]
        out += [(name, 5, 10_000, s) for s in range(2)]
        out += [(name, 5, 100_000, s) for s in range(2)]
        out += [(name, 10, 1000, s) for s in range(2)]
        out += [(name, 10, 10_000, s) for s in range(1)]
    return out


def run(out: str, quick: bool, workers: int, methods: list[str]) -> None:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = set()
    meta_needed = True
    if os.path.exists(out) and not quick:
        with open(out) as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        if r.get("meta"):
                            meta_needed = False
                        elif "key" in r:
                            done.add(r["key"])
                    except json.JSONDecodeError:
                        pass
    meta = {
        "meta": True,
        "script": "benchmarks/vine_standard.py",
        "machine": _cpu(),
        "platform": platform.platform(),
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "atomvine": av.__version__,
        "kernels": av.kernel_name(),
        "pyvinecopulib": getattr(pv, "__version__", None),
        "threads": 1,
        "workers": workers,
        "n_test": N_TEST,
        "methods": methods,
    }
    jobs = []
    for name, d, n, seed in plan(quick):
        missing = [m for m in methods if f"vine-std|{name}|{d}|{n}|{seed}|{m}" not in done]
        if missing:
            jobs.append((name, d, n, seed, N_TEST, missing))
    mode = "w" if quick else "a"
    with open(out, mode) as f:
        if quick or meta_needed:
            f.write(json.dumps(meta) + "\n")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for recs in ex.map(job, jobs):
                for r in recs:
                    f.write(json.dumps(r) + "\n")
                    print(
                        {
                            k: r.get(k)
                            for k in ("dgp", "d", "n", "seed", "method", "kl", "fit_s", "error")
                        },
                        flush=True,
                    )
                f.flush()


def report(path: str) -> None:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    meta = next((r for r in rows if r.get("meta")), {})
    rows = [r for r in rows if not r.get("meta") and "error" not in r]
    errs = [r for r in (json.loads(line) for line in open(path) if line.strip()) if "error" in r]
    print("Standard-suite mixed-family vine comparison; full Dissmann selection for every method.")
    print(
        f"machine: {meta.get('machine')} ({meta.get('platform')}); "
        f"{meta.get('cores')} logical CPUs, {meta.get('threads')} thread per fit, "
        f"{meta.get('workers')} workers, kernels={meta.get('kernels')}"
    )
    print(f"held-out n = {meta.get('n_test')}; mean over seeds (count in brackets)\n")
    for d in sorted({r["d"] for r in rows}):
        for name in DGPS:
            for n in sorted({r["n"] for r in rows if r["d"] == d and r["dgp"] == name}):
                sub = [r for r in rows if r["d"] == d and r["dgp"] == name and r["n"] == n]
                if not sub:
                    continue
                truth = np.mean([r["truth_ll"] for r in sub])
                print(f"{name:<14} d={d:<2} n={n:>6} (truth {truth:8.4f} ll/obs)")
                print(
                    f"  {'method':<10} {'test ll/obs':>11} {'KL (mnats)':>12} {'fit (s)':>9}"
                    "  families chosen"
                )
                for m in METHODS + ["sink4"]:
                    rs = [r for r in sub if r["method"] == m]
                    if not rs:
                        continue
                    ll = np.mean([r["test_ll"] for r in rs])
                    kl = 1e3 * np.mean([r["kl"] for r in rs])
                    sd = 1e3 * np.std([r["kl"] for r in rs])
                    fs = np.mean([r["fit_s"] for r in rs])
                    fam: dict[str, float] = {}
                    for r in rs:
                        for k, v in r["families"].items():
                            fam[k] = fam.get(k, 0.0) + v / len(rs)
                    fam_s = ", ".join(f"{k} {v:.1f}" for k, v in sorted(fam.items()) if v)
                    print(
                        f"  {m:<10} {ll:11.4f} {kl:7.1f} +-{sd:<5.1f}{fs:8.2f}  [{len(rs)}] {fam_s}"
                    )
                print()
    if errs:
        print(f"{len(errs)} error row(s):")
        for r in errs[:10]:
            print(" ", r["dgp"], r["d"], r["n"], r["seed"], r["method"], r["error"][:100])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/results/vine_standard_mixed.jsonl")
    ap.add_argument("--report")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--methods", default=",".join(METHODS))
    a = ap.parse_args()
    if a.report:
        report(a.report)
    else:
        methods = [m for m in a.methods.split(",") if m]
        bad = [m for m in methods if m not in ALL_METHODS]
        if bad:
            ap.error(f"unknown method(s): {bad}")
        run(a.out, a.quick, a.workers, methods)
