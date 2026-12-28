"""Benchmark suite for the atomvine white paper.

Writes one JSON object per line to --out and skips work already recorded there, so an
interrupted run can be restarted with the same command.

    python benchmarks/run.py --suite all --out benchmarks/out/results.jsonl --threads 10

Suites:
  vine      fit time and out-of-sample log-likelihood against pyvinecopulib (tll, parametric)
  pair      single pair copulas: KL divergence to the truth and fit time
  threads   atomvine fit time by number of threads
  dims      atomvine fit time for large d
  kernels   AVX2 against portable kernels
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
from dgp import REGISTRY  # noqa: E402

import atomvine as av  # noqa: E402

N_TEST = 20_000


def machine(label: str | None = None) -> dict:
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
        "kernels": av.kernel_name(),
        "label": label,
        "loadavg_start": loadavg,
    }


class Log:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done = set()
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    self.done.add(json.loads(line)["key"])
                except (json.JSONDecodeError, KeyError):
                    pass

    def write(self, row: dict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        self.done.add(row["key"])
        print(json.dumps({k: row[k] for k in row if k not in ("machine",)}), flush=True)


def pseudo(u: np.ndarray) -> np.ndarray:
    return av.to_pseudo_obs(u)


def fit_vine(method: str, u: np.ndarray, threads: int):
    t0 = time.perf_counter()
    if method == "atomvine":
        m = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(num_threads=threads))
    elif method == "pv-tll":
        m = pv.Vinecop.from_data(
            u, controls=pv.FitControlsVinecop(family_set=[pv.BicopFamily.tll], num_threads=threads)
        )
    elif method == "pv-parametric":
        m = pv.Vinecop.from_data(
            u, controls=pv.FitControlsVinecop(family_set=pv.parametric, num_threads=threads)
        )
    else:
        raise ValueError(method)
    return m, time.perf_counter() - t0


def log_density(m, u: np.ndarray) -> tuple[np.ndarray, int]:
    """Log-density at u, and how many points gave a non-finite density.

    pyvinecopulib occasionally returns NaN densities (seen with BB7 fits). Those points are
    dropped from the mean and counted in the "nonfinite" column, so the paper can report them.
    """
    if isinstance(m, (av.Vinecop, av.Bicop)):
        lf = m.logpdf(u)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            lf = np.log(np.maximum(m.pdf(u), 1e-300))
    ok = np.isfinite(lf)
    return np.where(ok, lf, np.nan), int((~ok).sum())


def mean_loglik(m, u: np.ndarray) -> tuple[float, int]:
    lf, bad = log_density(m, u)
    return float(np.nanmean(lf)), bad


def suite_vine(log: Log, threads: int, quick: bool, methods: list[str] | None = None) -> None:
    methods = methods or ["atomvine", "pv-tll", "pv-parametric"]
    dims = [5, 10] if quick else [5, 10, 20]
    ns = [1_000, 10_000] if quick else [1_000, 10_000, 100_000]
    for dgp_name in REGISTRY:
        for d in dims:
            for n in ns:
                seeds = range(3 if n >= 100_000 or quick else 5)
                for seed in seeds:
                    dgp = (
                        REGISTRY[dgp_name](d)
                        if dgp_name != "param-vine"
                        else REGISTRY[dgp_name](d, seed)
                    )
                    u_train = dgp.sample(n, 2 * seed)
                    u_test = dgp.sample(N_TEST, 2 * seed + 1)
                    truth = float(np.mean(dgp.logpdf(u_test)))
                    for method in methods:
                        # pyvinecopulib at d = 20, n = 1e5 takes hours per fit; skip it.
                        if method != "atomvine" and d >= 20 and n >= 100_000:
                            continue
                        key = f"vine|{dgp_name}|{d}|{n}|{seed}|{method}|{threads}"
                        if key in log.done:
                            continue
                        m, secs = fit_vine(method, pseudo(u_train), threads)
                        test_ll, bad = mean_loglik(m, u_test)
                        log.write(
                            {
                                "key": key,
                                "suite": "vine",
                                "dgp": dgp_name,
                                "d": d,
                                "n": n,
                                "seed": seed,
                                "method": method,
                                "threads": threads,
                                "fit_s": secs,
                                "test_ll": test_ll,
                                "nonfinite": bad,
                                "truth_ll": truth,
                                "npars": int(m.npars),
                            }
                        )


PAIR_CASES = [
    ("gaussian", lambda: pv.Bicop(family=pv.BicopFamily.gaussian, parameters=np.array([[0.5]]))),
    (
        "student",
        lambda: pv.Bicop(family=pv.BicopFamily.student, parameters=np.array([[0.5], [4.0]])),
    ),
    ("clayton", lambda: pv.Bicop(family=pv.BicopFamily.clayton, parameters=np.array([[3.0]]))),
    ("gumbel", lambda: pv.Bicop(family=pv.BicopFamily.gumbel, parameters=np.array([[2.5]]))),
    ("frank", lambda: pv.Bicop(family=pv.BicopFamily.frank, parameters=np.array([[8.0]]))),
    ("joe", lambda: pv.Bicop(family=pv.BicopFamily.joe, parameters=np.array([[3.0]]))),
    ("bb1", lambda: pv.Bicop(family=pv.BicopFamily.bb1, parameters=np.array([[1.0], [1.5]]))),
    (
        "clayton-270",
        lambda: pv.Bicop(family=pv.BicopFamily.clayton, rotation=270, parameters=np.array([[3.0]])),
    ),
]


def suite_pair(log: Log, quick: bool, methods: list[str] | None = None) -> None:
    methods = methods or ["atomvine", "pv-tll", "pv-parametric"]
    ns = [500, 2_000, 10_000] if quick else [500, 2_000, 10_000, 100_000]
    for name, make in PAIR_CASES:
        truth = make()
        for n in ns:
            for seed in range(3 if quick else 10):
                u = truth.sample(n, seeds=[seed + 1])
                ut = truth.sample(50_000, seeds=[10_000 + seed])
                lt = np.log(truth.pdf(ut))
                for method in methods:
                    key = f"pair|{name}|{n}|{seed}|{method}"
                    if key in log.done:
                        continue
                    up = pseudo(u)
                    t0 = time.perf_counter()
                    if method == "atomvine":
                        m = av.Bicop.from_data(up)
                        secs = time.perf_counter() - t0
                    else:
                        fs = [pv.BicopFamily.tll] if method == "pv-tll" else pv.parametric
                        m = pv.Bicop.from_data(up, controls=pv.FitControlsBicop(family_set=fs))
                        secs = time.perf_counter() - t0
                    lf, bad = log_density(m, ut)
                    log.write(
                        {
                            "key": key,
                            "suite": "pair",
                            "case": name,
                            "n": n,
                            "seed": seed,
                            "method": method,
                            "fit_s": secs,
                            "kl": float(np.nanmean(lt - lf)),
                            "nonfinite": bad,
                            "chosen": None if method == "atomvine" else str(m.family),
                        }
                    )


def suite_threads(log: Log, max_threads: int) -> None:
    dgp = REGISTRY["gauss-ar1"](10)
    u = pseudo(dgp.sample(100_000, 0))
    for t in sorted({1, 2, 4, 8, max_threads} & set(range(1, max_threads + 1))):
        for rep in range(3):
            key = f"threads|{t}|{rep}"
            if key in log.done:
                continue
            _, secs = fit_vine("atomvine", u, t)
            log.write(
                {
                    "key": key,
                    "suite": "threads",
                    "threads": t,
                    "rep": rep,
                    "d": 10,
                    "n": 100_000,
                    "fit_s": secs,
                }
            )


def suite_dims(log: Log, threads: int, quick: bool, methods: list[str] | None = None) -> None:
    allowed = methods or ["atomvine", "pv-tll"]
    for d in [25, 50] if quick else [25, 50, 100]:
        dgp = REGISTRY["gauss-ar1"](d)
        u = pseudo(dgp.sample(10_000, 0))
        ut = dgp.sample(N_TEST, 1)
        truth = float(np.mean(dgp.logpdf(ut)))
        dim_methods = ["atomvine"] + (["pv-tll"] if d <= 50 else [])
        for method in [m for m in dim_methods if m in allowed]:
            key = f"dims|{d}|{method}|{threads}"
            if key in log.done:
                continue
            m, secs = fit_vine(method, u, threads)
            log.write(
                {
                    "key": key,
                    "suite": "dims",
                    "d": d,
                    "n": 10_000,
                    "method": method,
                    "threads": threads,
                    "fit_s": secs,
                    "test_ll": mean_loglik(m, ut)[0],
                    "truth_ll": truth,
                }
            )


def suite_kernels(log: Log, threads: int) -> None:
    dgp = REGISTRY["gauss-ar1"](10)
    u = pseudo(dgp.sample(100_000, 0))
    original = av.kernel_name()
    for name in ("generic", "avx2"):
        if not av._core.set_kernels(name):
            continue
        for rep in range(3):
            key = f"kernels|{name}|{rep}|{threads}"
            if key in log.done:
                continue
            _, secs = fit_vine("atomvine", u, threads)
            log.write(
                {
                    "key": key,
                    "suite": "kernels",
                    "kernels": name,
                    "rep": rep,
                    "threads": threads,
                    "d": 10,
                    "n": 100_000,
                    "fit_s": secs,
                }
            )
    av._core.set_kernels(original)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all")
    ap.add_argument("--out", default="benchmarks/out/results.jsonl")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--quick", action="store_true", help="small grid for testing the harness")
    ap.add_argument(
        "--methods",
        default=None,
        help="comma-separated subset of atomvine,pv-tll,pv-parametric (pair/vine/dims)",
    )
    ap.add_argument("--label", default=None, help="label recorded in the .machine.json metadata")
    a = ap.parse_args()
    methods = None if a.methods is None else [m.strip() for m in a.methods.split(",") if m.strip()]
    if methods is not None:
        valid = {"atomvine", "pv-tll", "pv-parametric"}
        unknown = [m for m in methods if m not in valid]
        if unknown or not methods:
            raise SystemExit(f"unknown --methods entries: {unknown or a.methods!r}")
    log = Log(Path(a.out))
    meta = Path(a.out).with_suffix(".machine.json")
    meta.write_text(json.dumps(machine(a.label), indent=2))
    suites = (
        ["pair", "threads", "kernels", "dims", "vine"] if a.suite == "all" else a.suite.split(",")
    )
    for s in suites:
        print(f"== suite {s}", flush=True)
        if s == "vine":
            suite_vine(log, a.threads, a.quick, methods)
        elif s == "pair":
            suite_pair(log, a.quick, methods)
        elif s == "threads":
            if methods is None or "atomvine" in methods:
                suite_threads(log, a.threads)
        elif s == "dims":
            suite_dims(log, a.threads, a.quick, methods)
        elif s == "kernels":
            if methods is None or "atomvine" in methods:
                suite_kernels(log, a.threads)
        else:
            raise SystemExit(f"unknown suite {s}")


if __name__ == "__main__":
    main()
