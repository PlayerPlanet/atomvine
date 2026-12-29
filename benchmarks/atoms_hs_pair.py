"""Pair-level accuracy, EDF, timing and memory benchmark: ATOMS-HS vs ATOMS8 and sink4.

Shapes
------
* the six core Gaussian-mixture copulas of ``benchmarks/odd_shapes.py`` (``--shape-set core``,
  default) or all nine (``--shape-set all``),
* smooth / parametric copulas: Gaussian(rho = 0.5, 0.7, 0.9, 0.99), Student-t(df=4, rho=0.7),
  Clayton(3), Clayton(10), Gumbel(3), Frank(5) and Frank(20) (strong dependence).

Methods
-------
``atoms8`` (default penalised ATOMS8), ``sink4-auto`` (``Sink4Bicop`` auto penalty),
``atoms_hs-auto`` (``AtomsHSBicop`` auto penalty) and ``atoms_hs-fixed`` (lam=3, power=4).
Additional ablation methods can be requested with ``--methods``:
``sink4-fixed``, ``atoms8-mle``, ``atoms_hs-q10``, ``atoms_hs-Z5`` and
``atoms_hs-atoms16``.

Metrics
-------
Held-out KL(true || fit) in nats on fresh samples, effective degrees of freedom (EDF), wall
time per fit, point-evaluation ns/point for logpdf/hfunc/hinv/cdf on 100k rows of a
representative fitted pair, and approximate marginal RSS memory per fitted copula.

Timings are wall-clock measurements on a shared host and are approximate/noisy; use the
medians and compare methods measured back-to-back in the same process rather than treating
absolute milliseconds as portable.

Usage
-----
    python benchmarks/atoms_hs_pair.py --out benchmarks/results/atoms_hs_pair.jsonl
    python benchmarks/atoms_hs_pair.py --methods atoms8,sink4-auto,atoms_hs-auto,atoms_hs-fixed
    python benchmarks/atoms_hs_pair.py --report benchmarks/results/atoms_hs_pair.jsonl \
        --report-out benchmarks/results/atoms_hs_pair_report.md
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.special import gammaln, ndtr  # noqa: E402
from scipy.stats import norm, t as student_t  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from odd_shapes import SHAPE_SETS  # noqa: E402

import atomvine as av  # noqa: E402

warnings.simplefilter("ignore", FutureWarning)
from atomvine.experimental import (  # noqa: E402
    AtomsHSBicop,
    FitControlsAtomsHS,
    FitControlsSink4,
    Sink4Bicop,
)


# --------------------------------------------------------------------------- shapes
class ParametricShape:
    group = "parametric"

    def __init__(self, name: str, note: str):
        self.name = name
        self.note = note

    def sample(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class GaussianShape(ParametricShape):
    def __init__(self, rho: float):
        super().__init__(f"gaussian-{rho:g}", f"Gaussian copula rho={rho:g}")
        self.rho = rho

    def sample(self, n, seed):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, 2))
        z[:, 1] = self.rho * z[:, 0] + math.sqrt(1.0 - self.rho**2) * z[:, 1]
        u = np.clip(ndtr(z), 1e-12, 1.0 - 1e-12)
        x, y = z[:, 0], z[:, 1]
        rho = self.rho
        lc = -0.5 * math.log(1.0 - rho * rho) - (
            rho * rho * (x * x + y * y) - 2.0 * rho * x * y
        ) / (2.0 * (1.0 - rho * rho))
        return u, lc


class StudentTShape(ParametricShape):
    def __init__(self, df: float, rho: float):
        super().__init__(f"t{df:g}-{rho:g}", f"Student-t copula df={df:g}, rho={rho:g}")
        self.df = df
        self.rho = rho

    def sample(self, n, seed):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, 2))
        rho = self.rho
        z[:, 1] = rho * z[:, 0] + math.sqrt(1.0 - rho * rho) * z[:, 1]
        w = rng.chisquare(self.df, size=n)
        x = z * np.sqrt(self.df / w)[:, None]
        u = np.clip(student_t.cdf(x, self.df), 1e-12, 1.0 - 1e-12)
        nu = self.df
        quad = (x[:, 0] ** 2 - 2.0 * rho * x[:, 0] * x[:, 1] + x[:, 1] ** 2) / (
            1.0 - rho * rho
        )
        # log f_mvt - sum log f_t(scale=1)
        log_mvt = (
            gammaln((nu + 2.0) / 2.0)
            - gammaln(nu / 2.0)
            - math.log(nu * math.pi)
            - 0.5 * math.log(1.0 - rho * rho)
            - 0.5 * (nu + 2.0) * np.log1p(quad / nu)
        )
        log_marg = (
            gammaln((nu + 1.0) / 2.0)
            - gammaln(nu / 2.0)
            - 0.5 * math.log(nu * math.pi)
        )
        lc = log_mvt - (
            2.0 * log_marg
            - 0.5 * (nu + 1.0)
            * (np.log1p(x[:, 0] ** 2 / nu) + np.log1p(x[:, 1] ** 2 / nu))
        )
        return u, lc


class ClaytonShape(ParametricShape):
    def __init__(self, alpha: float):
        super().__init__(f"clayton-{alpha:g}", f"Clayton copula alpha={alpha:g}")
        self.alpha = alpha

    def sample(self, n, seed):
        rng = np.random.default_rng(seed)
        alpha = self.alpha
        u = rng.random(n)
        p = rng.random(n)
        v = np.power(1.0 + np.power(u, -alpha) * (np.power(p, -alpha / (alpha + 1.0)) - 1.0),
                     -1.0 / alpha)
        uv = np.clip(np.column_stack([u, v]), 1e-12, 1.0 - 1e-12)
        uu, vv = uv[:, 0], uv[:, 1]
        logterm = np.log(uu ** (-alpha) + vv ** (-alpha) - 1.0)
        lc = (
            math.log(alpha + 1.0)
            - (alpha + 1.0) * (np.log(uu) + np.log(vv))
            - (2.0 + 1.0 / alpha) * logterm
        )
        return uv, lc


class GumbelShape(ParametricShape):
    def __init__(self, theta: float):
        super().__init__(f"gumbel-{theta:g}", f"Gumbel copula theta={theta:g}")
        self.theta = theta

    def sample(self, n, seed):
        rng = np.random.default_rng(seed)
        beta = self.theta
        alpha = 1.0 / beta
        # Kanter's positive alpha-stable sampler: Laplace transform exp(-s^alpha).
        ang = rng.uniform(0.0, math.pi, size=n)
        e = rng.exponential(1.0, size=n)
        w = (
            np.sin(alpha * ang) / np.power(np.sin(ang), 1.0 / alpha)
        ) * np.power(np.sin((1.0 - alpha) * ang) / e, (1.0 - alpha) / alpha)
        e1 = rng.exponential(1.0, size=n)
        e2 = rng.exponential(1.0, size=n)
        u = np.exp(-np.power(e1 / w, alpha))
        v = np.exp(-np.power(e2 / w, alpha))
        uv = np.clip(np.column_stack([u, v]), 1e-12, 1.0 - 1e-12)
        uu, vv = uv[:, 0], uv[:, 1]
        x, y = -np.log(uu), -np.log(vv)
        r = np.power(x**beta + y**beta, 1.0 / beta)
        lc = (
            -r
            + x
            + y
            + (beta - 1.0) * (np.log(x) + np.log(y))
            + (2.0 - 2.0 * beta) * np.log(r)
            + np.log1p((beta - 1.0) / r)
        )
        return uv, lc


class FrankShape(ParametricShape):
    def __init__(self, theta: float):
        super().__init__(f"frank-{theta:g}", f"Frank copula theta={theta:g}")
        self.theta = theta

    def sample(self, n, seed):
        rng = np.random.default_rng(seed)
        theta = self.theta
        u = rng.random(n)
        p = rng.random(n)
        D = math.expm1(-theta)
        A = np.expm1(-theta * u)
        denom = np.exp(-theta * u) - p * A
        B = p * D / denom
        v = -np.log1p(B) / theta
        uv = np.clip(np.column_stack([u, v]), 1e-12, 1.0 - 1e-12)
        uu, vv = uv[:, 0], uv[:, 1]
        den = (1.0 - np.exp(-theta * uu)) * (1.0 - np.exp(-theta * vv)) - (
            1.0 - math.exp(-theta)
        )
        lc = (
            math.log(theta)
            + math.log1p(-math.exp(-theta))
            - theta * (uu + vv)
            - 2.0 * np.log(np.abs(den))
        )
        return uv, lc


def parametric_shapes() -> list[ParametricShape]:
    return [
        GaussianShape(0.5),
        GaussianShape(0.7),
        GaussianShape(0.9),
        GaussianShape(0.99),
        StudentTShape(4.0, 0.7),
        ClaytonShape(3.0),
        ClaytonShape(10.0),
        GumbelShape(3.0),
        FrankShape(5.0),
        FrankShape(20.0),
    ]


# --------------------------------------------------------------------------- methods
DEFAULT_METHODS = ["atoms8", "sink4-auto", "atoms_hs-auto", "atoms_hs-fixed"]
ALL_METHODS = DEFAULT_METHODS + [
    "sink4-fixed",
    "atoms8-mle",
    "atoms_hs-q10",
    "atoms_hs-Z5",
    "atoms_hs-atoms16",
]


def fit_method(method: str, u: np.ndarray):
    if method == "atoms8":
        return av.Bicop.from_data(u)
    if method == "atoms8-mle":
        return av.Bicop.from_data(u, controls=av.FitControlsBicop(penalty=0.0))
    if method == "sink4-auto":
        return Sink4Bicop.from_data(u, FitControlsSink4(auto=True, num_threads=1))
    if method == "sink4-fixed":
        return Sink4Bicop.from_data(u, FitControlsSink4(auto=False, lam=3.0, q=4.0))
    if method == "atoms_hs-auto":
        return AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=True))
    if method == "atoms_hs-fixed":
        return AtomsHSBicop.from_data(
            u, FitControlsAtomsHS(auto=False, lam=3.0, power=4.0)
        )
    if method == "atoms_hs-q10":
        return AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=True, q=10, d_herm=4))
    if method == "atoms_hs-Z5":
        return AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=True, Z=5.0))
    if method == "atoms_hs-atoms16":
        return AtomsHSBicop.from_data(u, FitControlsAtomsHS(auto=True, atoms=16))
    raise ValueError(method)


def chosen_desc(m) -> str | None:
    if isinstance(m, av.Bicop):
        return "mle" if np.all(m.parameters == 0.0) else None
    if isinstance(m, Sink4Bicop):
        pen = m.penalty
        return None if pen is None else f"lam={pen[0]:g},q={pen[1]:g}"
    if isinstance(m, AtomsHSBicop):
        pen = m.penalty
        return None if pen is None else f"lam={pen[0]:g},power={pen[1]:g}"
    return None


def chosen_fields(m) -> dict:
    if isinstance(m, Sink4Bicop):
        pen = m.penalty
        return {
            "chosen": chosen_desc(m),
            "lam": None if pen is None else float(pen[0]),
            "power_or_q": None if pen is None else float(pen[1]),
        }
    if isinstance(m, AtomsHSBicop):
        pen = m.penalty
        return {
            "chosen": chosen_desc(m),
            "lam": None if pen is None else float(pen[0]),
            "power_or_q": None if pen is None else float(pen[1]),
        }
    return {"chosen": chosen_desc(m), "lam": None, "power_or_q": None}


def _cpu() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def loadavg() -> float:
    try:
        return os.getloadavg()[0]
    except OSError:
        return float("nan")


def _finite(x):
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


WARM = FitControlsAtomsHS(auto=False, lam=3.0, power=4.0)


def warm_up() -> None:
    rng = np.random.default_rng(0)
    u = av.to_pseudo_obs(rng.standard_normal((300, 2)))
    av.Bicop.from_data(u)
    Sink4Bicop.from_data(u, FitControlsSink4(auto=True))
    AtomsHSBicop.from_data(u, WARM)


# --------------------------------------------------------------------------- run
def run(args) -> None:
    ns = [int(x) for x in str(args.ns).split(",") if x.strip()]
    seeds = [int(x) for x in str(args.seeds).split(",") if x.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in ALL_METHODS]
    if unknown:
        raise SystemExit(f"unknown method(s): {', '.join(unknown)}")
    shapes = list(SHAPE_SETS["core"])
    if args.shape_set == "all":
        shapes += list(SHAPE_SETS["paper"])
    shapes += parametric_shapes()
    warm_up()

    rows: list[dict] = []
    meta = {
        "meta": True,
        "script": "benchmarks/atoms_hs_pair.py",
        "machine": _cpu(),
        "platform": platform.platform(),
        "cores": os.cpu_count(),
        "atomvine": av.__version__,
        "kernels": av.kernel_name(),
        "loadavg_start": loadavg(),
        "ns": ns,
        "seeds": seeds,
        "n_test": args.n_test,
        "methods": methods,
        "notes": (
            "shared-host wall-clock timings (approximate, noisy); KL in nats "
            "(mean true log-density - mean fitted logpdf on held-out rows); "
            "memory is marginal RSS per retained fitted Python+C++ object"
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(json.dumps(meta) + "\n")

    def write(row: dict) -> None:
        rows.append(row)
        with open(out_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    print(f"running {len(shapes)} shapes x {len(ns)} n x {len(seeds)} seeds x {len(methods)} methods", flush=True)
    for si, shape in enumerate(shapes):
        group = getattr(shape, "group", "odd")
        for seed in seeds:
            ut, lt = shape.sample(args.n_test, 10_000 + seed)
            for n in ns:
                raw, _ = shape.sample(n, seed + 1)
                up = np.ascontiguousarray(av.to_pseudo_obs(raw))
                for method in methods:
                    key = f"{shape.name}|{n}|{seed}|{method}"
                    t0 = time.perf_counter()
                    try:
                        m = fit_method(method, up)
                        fit_s = time.perf_counter() - t0
                        t1 = time.perf_counter()
                        lf = m.logpdf(ut)
                        score_s = time.perf_counter() - t1
                        ok = np.isfinite(lf)
                        rec = {
                            "kind": "pair",
                            "key": key,
                            "shape": shape.name,
                            "shape_group": group,
                            "n": n,
                            "seed": seed,
                            "method": method,
                            "n_test": int(args.n_test),
                            "kl": _finite(np.mean(lt[ok] - lf[ok])),
                            "nonfinite": int((~ok).sum()),
                            "mean_loglik_test": _finite(np.mean(lf[ok])),
                            "fit_s": fit_s,
                            "score_s": score_s,
                            "edf": _finite(getattr(m, "edf", None)),
                            "npars": _finite(getattr(m, "npars", None)),
                            "iterations": _finite(getattr(m, "fit_iterations", None)),
                            "nobs": _finite(getattr(m, "nobs", None)),
                            **chosen_fields(m),
                        }
                    except Exception as exc:  # record and keep going
                        rec = {
                            "kind": "pair",
                            "key": key,
                            "shape": shape.name,
                            "shape_group": group,
                            "n": n,
                            "seed": seed,
                            "method": method,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    write(rec)
                    print(
                        f"[{si + 1}/{len(shapes)}] {key} "
                        f"kl={rec.get('kl')} edf={rec.get('edf')} fit_ms="
                        f"{rec.get('fit_s', float('nan')) * 1e3:.2f}"
                        + (f" ERROR={rec['error']}" if "error" in rec else ""),
                        flush=True,
                    )

    # ---- representative point-evaluation timing ----
    if not args.no_eval_timing:
        rep_shape = parametric_shapes()[1]  # gaussian-0.7
        rep_raw, _ = rep_shape.sample(5000, 4242)
        rep_u = av.to_pseudo_obs(rep_raw)
        q = np.random.default_rng(0).random((int(args.eval_rows), 2))
        for method in methods:
            try:
                m = fit_method(method, rep_u)
            except Exception as exc:
                write(
                    {
                        "kind": "eval",
                        "method": method,
                        "shape": rep_shape.name,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            for op in ("logpdf", "hfunc1", "hfunc2", "hinv1", "hinv2", "cdf"):
                fn = getattr(m, op)
                fn(q[:32])  # warm lazy tables / dispatch
                times = []
                for _ in range(int(args.eval_reps)):
                    t0 = time.perf_counter()
                    fn(q)
                    times.append(time.perf_counter() - t0)
                times = np.asarray(times)
                write(
                    {
                        "kind": "eval",
                        "method": method,
                        "shape": rep_shape.name,
                        "op": op,
                        "rows": int(q.shape[0]),
                        "reps": int(args.eval_reps),
                        "min_s": _finite(times.min()),
                        "median_s": _finite(np.median(times)),
                        "min_ns_per_point": _finite(times.min() / len(q) * 1e9),
                        "median_ns_per_point": _finite(np.median(times) / len(q) * 1e9),
                    }
                )
                print(
                    f"eval {method} {op}: {times.min() / len(q) * 1e9:.1f} ns/pt",
                    flush=True,
                )

    # ---- approximate per-copula memory footprint (fresh child process per measurement) ----
    if not args.no_memory:
        script = str(Path(__file__).resolve())
        for method in methods:
            for mode in ("fit_state", "eval_ready"):
                k = int(args.memory_k if mode == "fit_state" else min(args.memory_k, 24))
                proc = subprocess.run(
                    [sys.executable, script, "--memory-child", method, mode, str(k)],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                if proc.returncode != 0:
                    write(
                        {
                            "kind": "memory",
                            "method": method,
                            "mode": mode,
                            "error": (proc.stderr or proc.stdout).strip()[-300:],
                        }
                    )
                    continue
                rec = json.loads(proc.stdout.strip().splitlines()[-1])
                rec.update(kind="memory", method=method, mode=mode, k=k)
                rec["note"] = (
                    "approximate marginal RSS delta in a fresh child process; "
                    "includes Python wrapper + C++ state; shared-host/allocator noise"
                )
                write(rec)
                print(
                    f"memory {method} {mode}: "
                    f"{(rec.get('bytes_per_copula') or 0) / 1024:.1f} KiB/copula",
                    flush=True,
                )
        meta["loadavg_end"] = loadavg()
        with open(out_path) as f:
            first = f.readline()
            rest = f.read()
        with open(out_path, "w") as f:
            f.write(json.dumps(meta) + "\n" + rest)


def memory_child(method: str, mode: str, k: int) -> None:
    import psutil

    warnings.simplefilter("ignore", FutureWarning)
    rng = np.random.default_rng(7)
    mem_data = av.to_pseudo_obs(rng.standard_normal((1000, 2)))
    mem_probe = np.array([[0.2, 0.3], [0.6, 0.7]])
    # Initialise module-level grids/bases and warm up lazily built evaluation tables.
    w = fit_method(method, mem_data)
    if mode == "eval_ready":
        w.logpdf(mem_probe)
        w.hfunc1(mem_probe)
        w.hinv1(mem_probe)
    del w
    gc.collect()
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    keep = []
    for _ in range(k):
        obj = fit_method(method, mem_data)
        if mode == "eval_ready":
            obj.logpdf(mem_probe)
            obj.hfunc1(mem_probe)
            obj.hinv1(mem_probe)
        keep.append(obj)
    gc.collect()
    rss1 = proc.memory_info().rss
    delta = rss1 - rss0
    print(
        json.dumps(
            {
                "rss_delta_bytes": int(delta),
                "bytes_per_copula": _finite(delta / max(k, 1)),
                "k": k,
            }
        )
    )


# --------------------------------------------------------------------------- report
def load_rows(path: str) -> tuple[dict, list[dict]]:
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    meta = next((r for r in rows if r.get("meta")), {})
    return meta, [r for r in rows if not r.get("meta")]


def report(path: str, out: str | None = None) -> str:
    meta, rows = load_rows(path)
    pair = [r for r in rows if r.get("kind") == "pair" and "kl" in r]
    evals = [r for r in rows if r.get("kind") == "eval"]
    mem = [r for r in rows if r.get("kind") == "memory"]
    methods = list(dict.fromkeys(r["method"] for r in pair))
    if not methods:
        methods = list(meta.get("methods", []))
    shapes = list(dict.fromkeys(r["shape"] for r in pair))
    ns = sorted({r["n"] for r in pair})
    lines: list[str] = []
    lines.append("# ATOMS-HS pair benchmark report")
    lines.append("")
    lines.append(
        f"Machine: {meta.get('machine')} ({meta.get('platform')}), "
        f"cores={meta.get('cores')}, atomvine={meta.get('atomvine')}, "
        f"kernels={meta.get('kernels')}, start loadavg={meta.get('loadavg_start')}"
    )
    lines.append("")
    lines.append(
        "Timings are wall-clock on a shared host and are approximate/noisy; "
        "KL is held-out KL(true || fit) in nats (lower is better), mean over seeds."
    )
    lines.append("")
    # mean KL by shape and n
    lines.append("## Mean held-out KL (nats) by shape and n")
    lines.append("")
    lines.append("| shape | n | " + " | ".join(methods) + " |")
    lines.append("|---|---:|" + "|".join(["---:"] * len(methods)) + "|")
    for shape in shapes:
        for n in ns:
            cells = []
            for m in methods:
                vals = [
                    r["kl"]
                    for r in pair
                    if r["shape"] == shape and r["n"] == n and r["method"] == m
                ]
                cells.append(f"{np.mean(vals):.5f}" if vals else "")
            lines.append(f"| {shape} | {n} | " + " | ".join(cells) + " |")
    lines.append("")
    # aggregate table
    lines.append("## Aggregate pair accuracy, EDF and fit time")
    lines.append("")
    lines.append(
        "| method | mean KL | median KL | median EDF | median fit ms | "
        "median fit ms (n>=2000) | median score ms |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in methods:
        rs = [r for r in pair if r["method"] == m]
        kl = [r["kl"] for r in rs]
        edfs = [r["edf"] for r in rs if r.get("edf") is not None]
        fts = [r["fit_s"] for r in rs]
        big = [r["fit_s"] for r in rs if r["n"] >= 2000]
        scs = [r["score_s"] for r in rs if r.get("score_s") is not None]
        lines.append(
            f"| {m} | {np.mean(kl):.5f} | {np.median(kl):.5f} | "
            f"{np.median(edfs) if edfs else float('nan'):.2f} | "
            f"{np.median(fts) * 1e3:.2f} | "
            f"{(np.median(big) * 1e3) if big else float('nan'):.2f} | "
            f"{np.median(scs) * 1e3 if scs else float('nan'):.2f} |"
        )
    lines.append("")
    # mean KL by n averaged over shapes
    lines.append("## Mean held-out KL by n (averaged over shapes)")
    lines.append("")
    lines.append("| n | " + " | ".join(methods) + " |")
    lines.append("|---:|" + "|".join(["---:"] * len(methods)) + "|")
    for n in ns:
        cells = []
        for m in methods:
            vals = [r["kl"] for r in pair if r["n"] == n and r["method"] == m]
            cells.append(f"{np.mean(vals):.5f}" if vals else "")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines.append("")
    # EDF by shape at largest n / maybe table full
    lines.append("## Median EDF by shape at largest n")
    lines.append("")
    lines.append("| shape | " + " | ".join(methods) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(methods)) + "|")
    nmax = max(ns)
    for shape in shapes:
        cells = []
        for m in methods:
            vals = [
                r["edf"]
                for r in pair
                if r["shape"] == shape and r["n"] == nmax and r["method"] == m and r.get("edf") is not None
            ]
            cells.append(f"{np.median(vals):.2f}" if vals else "")
        lines.append(f"| {shape} | " + " | ".join(cells) + " |")
    lines.append("")
    # chosen penalties summary
    lines.append("## Chosen penalties")
    lines.append("")
    lines.append("| method | penalty counts |")
    lines.append("|---|---|")
    for m in methods:
        vals = [r.get("chosen") or "-" for r in pair if r["method"] == m]
        counts: dict[str, int] = {}
        for v in vals:
            counts[v] = counts.get(v, 0) + 1
        desc = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
        lines.append(f"| {m} | {desc} |")
    lines.append("")
    if evals:
        lines.append("## Point evaluation (representative gaussian-0.7 pair; ns/point, min over reps)")
        lines.append("")
        ops = list(dict.fromkeys(r["op"] for r in evals if "op" in r))
        lines.append("| method | " + " | ".join(ops) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(ops)) + "|")
        for m in methods:
            cells = []
            for op in ops:
                v = [
                    r["min_ns_per_point"]
                    for r in evals
                    if r["method"] == m and r.get("op") == op and r.get("min_ns_per_point") is not None
                ]
                cells.append(f"{min(v):.1f}" if v else "")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    if mem:
        lines.append("## Approximate marginal memory per fitted copula (KiB, RSS delta / k)")
        lines.append("")
        modes = list(dict.fromkeys(r.get("mode") for r in mem if "mode" in r))
        lines.append("| method | " + " | ".join(modes) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(modes)) + "|")
        for m in methods:
            cells = []
            for mode in modes:
                v = [
                    r["bytes_per_copula"]
                    for r in mem
                    if r["method"] == m and r.get("mode") == mode and r.get("bytes_per_copula") is not None
                ]
                cells.append(f"{v[-1] / 1024:.1f}" if v else "")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    errors = [r for r in rows if "error" in r]
    if errors:
        lines.append(f"## Failures ({len(errors)})")
        lines.append("")
        for e in errors[:20]:
            lines.append(f"- {e.get('method')} {e.get('shape', '')} {e.get('n', '')}: {e['error']}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="benchmarks/results/atoms_hs_pair.jsonl")
    ap.add_argument("--ns", default="500,2000,10000", help="comma-separated training sizes")
    ap.add_argument("--seeds", default="0,1,2", help="comma-separated seed indices")
    ap.add_argument("--n-test", type=int, default=10_000)
    ap.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="comma-separated, from: " + ", ".join(ALL_METHODS),
    )
    ap.add_argument("--shape-set", choices=("core", "all"), default="core")
    ap.add_argument("--eval-rows", type=int, default=100_000)
    ap.add_argument("--eval-reps", type=int, default=3)
    ap.add_argument("--no-eval-timing", action="store_true")
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--memory-k", type=int, default=48)
    ap.add_argument("--report", metavar="JSONL")
    ap.add_argument("--report-out", metavar="MD")
    ap.add_argument("--memory-child", nargs=3, metavar=("METHOD", "MODE", "K"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.memory_child:
        method, mode, k = a.memory_child
        memory_child(method, mode, int(k))
    elif a.report:
        report(a.report, a.report_out)
    else:
        run(a)


if __name__ == "__main__":
    main()
