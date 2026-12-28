"""Benchmarks of sink4 and kde4 against ATOMS8 and pyvinecopulib's tll.

    python -m research.fp4.bench kl      -> results/kl.csv, results/kl_summary.csv
    python -m research.fp4.bench fp4     -> results/fp4_loss.csv, results/fp4_loss_summary.csv
    python -m research.fp4.bench eval    -> results/eval_speed.csv

kl:   KL divergence to the truth (mean of log c - log c_hat over 50 000 fresh draws) on the
      eight parametric pair copulas of benchmarks/run.py and the three Gaussian-mixture copulas
      of arXiv:1603.04229, n = 1e3 and 1e4, fitted to pseudo-observations.
fp4:  the same sink4 fit with its GEMMs in emulated NVFP4 / MXFP4 (several strategies) against
      FP32 and FP64, and with the fitted parameters stored in FP4.
eval: time per call of pdf, h-functions and their inverses, and table sizes.

Fit times of sink4 and kde4 are those of a numpy prototype and are not comparable with the
compiled libraries.
"""

from __future__ import annotations

import csv
import itertools
import sys
import time
import warnings
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyvinecopulib as pv

import atomvine as av

from . import cases, fp4, kde4, sink4

OUT = Path(__file__).resolve().parent / "results"
NS = [1000, 10_000]
N_TEST = 50_000
METHODS = ("atoms8", "tll", "sink4", "sink4-auto", "sink4-noatoms", "kde4")


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _data(name, n, seed):
    truth = cases.benchmark_cases()[name]
    ut, lt = truth.sample_with_truth(N_TEST, 10_000 + seed)
    up = av.to_pseudo_obs(truth.sample_with_truth(n, seed + 1)[0])
    return up, ut, lt


def _kl(lt, lf):
    ok = np.isfinite(lf)
    return float(np.mean(lt[ok] - lf[ok])), int((~ok).sum())


def _kl_job(job):
    warnings.simplefilter("ignore")
    name, n, seed = job
    up, ut, lt = _data(name, n, seed)
    bs = sink4.basis()
    rows = []
    for method in METHODS:
        extra = {}
        t0 = time.perf_counter()
        if method == "atoms8":
            m = av.Bicop.from_data(np.ascontiguousarray(up))
            secs = time.perf_counter() - t0
            lf = m.logpdf(np.ascontiguousarray(ut))
            extra["edf"] = m.edf
        elif method == "tll":
            m = pv.Bicop.from_data(
                np.asfortranarray(up), controls=pv.FitControlsBicop(family_set=[pv.BicopFamily.tll])
            )
            secs = time.perf_counter() - t0
            with np.errstate(divide="ignore", invalid="ignore"):
                lf = np.log(m.pdf(np.asfortranarray(ut)))
        elif method == "kde4":
            c, s = kde4.fit_data(up, bs.grid)
            secs = time.perf_counter() - t0
            lf = c.logpdf(ut)
            extra["passes"] = s
        else:
            N = bs.grid.counts(up)
            if method == "sink4-auto":
                f = sink4.fit_auto(N, bs)
                extra["penalty"] = f"{f.penalty[0]:g}/{f.penalty[1]:g}"
            else:
                f = sink4.fit(N, bs, atoms=method != "sink4-noatoms")
            secs = time.perf_counter() - t0
            c = f.copula
            lf = c.logpdf(ut)
            extra.update(edf=f.edf, iterations=f.iterations, sweeps=f.sinkhorn_sweeps,
                         margin_error=c.margin_error(), grad_inf=f.grad_inf)  # fmt: skip
        kl, bad = _kl(lt, lf)
        rows.append(dict(case=name, n=n, seed=seed, method=method, kl=kl, nonfinite=bad,
                         fit_s=secs, **extra))  # fmt: skip
    return rows


def _summary(rows, key="method"):
    cell = defaultdict(list)
    for r in rows:
        cell[(r["case"], r["n"], r[key])].append(r["kl"])
    out = []
    for (case, n, m), v in cell.items():
        out.append(dict(case=case, n=n, **{key: m}, kl_mnats=1e3 * np.mean(v),
                        se_mnats=1e3 * np.std(v, ddof=1) / np.sqrt(len(v)), reps=len(v)))  # fmt: skip
    return out


def kl(procs=8):
    jobs = []
    for name in cases.benchmark_cases():
        seeds = 10 if name.startswith("mixture") else 5
        jobs += list(itertools.product([name], NS, range(seeds)))
    with Pool(procs) as pool:
        rows = [r for rs in pool.map(_kl_job, jobs, chunksize=1) for r in rs]
    _write(OUT / "kl.csv", rows)
    summ = _summary(rows)
    _write(OUT / "kl_summary.csv", summ)
    table = {(s["case"], s["n"], s["method"]): s["kl_mnats"] for s in summ}
    for n in NS:
        print(f"\nKL in milli-nats, n = {n}")
        print(f"{'case':14s}" + "".join(f"{m:>15s}" for m in METHODS))
        for name in cases.benchmark_cases():
            print(f"{name:14s}" + "".join(f"{table[(name, n, m)]:15.2f}" for m in METHODS))


# ---- FP4 against FP32 / FP64 --------------------------------------------------------------
A = sink4.Arith
VARIANTS = {
    "fp64": A(),
    "fp32 grad+hess": A(grad="fp32", hess="fp32"),
    "nvfp4 hess 1 plane, fp64 grad": A(hess="nvfp4"),
    "nvfp4 hess 2 planes, fp64 grad": A(hess="nvfp4", hess_planes=2),
    "nvfp4 hess 3 planes, fp64 grad": A(hess="nvfp4", hess_planes=3),
    "nvfp4 grad 1 plane": A(grad="nvfp4"),
    "nvfp4 grad 1 plane stochastic": A(grad="nvfp4", stochastic=True),
    "nvfp4 grad 2 planes": A(grad="nvfp4", grad_planes=2),
    "nvfp4 grad 3 planes": A(grad="nvfp4", grad_planes=3),
    "nvfp4 grad 1 plane + fp64 polish": A(grad="nvfp4", polish=20),
    "nvfp4 grad feedback": A(grad="nvfp4", feedback=True),
    "mxfp4 grad feedback": A(grad="mxfp4", feedback=True),
    "nvfp4 grad feedback + hess 3 planes": A(grad="nvfp4", feedback=True, hess="nvfp4",
                                             hess_planes=3),  # fmt: skip
    "mxfp4 grad feedback + hess 3 planes": A(grad="mxfp4", feedback=True, hess="mxfp4",
                                             hess_planes=3),  # fmt: skip
}
STORED = {
    "params nvfp4 1 plane": ("nvfp4", 1),
    "params nvfp4 2 planes": ("nvfp4", 2),
    "params mxfp4 1 plane": ("mxfp4", 1),
}


def _fp4_job(job):
    warnings.simplefilter("ignore")
    name, n, seed = job
    up, ut, lt = _data(name, n, seed)
    bs = sink4.basis()
    N = bs.grid.counts(up)
    rows, ref = [], None
    for vname, arith in VARIANTS.items():
        f = sink4.fit(N, bs, arith=arith, maxit=100)
        c = f.copula
        lf = c.logpdf(ut)
        if ref is None:
            ref, ref_lf = f, lf
        rows.append(dict(
            case=name, n=n, seed=seed, variant=vname, kl=_kl(lt, lf)[0],
            kl_to_fp64_fit=float(np.mean(ref_lf - lf)), objective_gap=ref.objective - f.objective,
            grad_inf=f.grad_inf, iterations=f.iterations, margin_error=c.margin_error(),
        ))  # fmt: skip
    for vname, (fmt, planes) in STORED.items():
        th = sum(fp4.split(ref.theta, planes, fmt))
        ga = sum(fp4.split(ref.gamma, planes, fmt))
        c = sink4.from_theta(bs, th.astype(np.float64), ga.astype(np.float64))
        lf = c.logpdf(ut)
        rows.append(dict(
            case=name, n=n, seed=seed, variant=vname, kl=_kl(lt, lf)[0],
            kl_to_fp64_fit=float(np.mean(ref_lf - lf)), objective_gap=float("nan"),
            grad_inf=float("nan"), iterations=0, margin_error=c.margin_error(),
        ))  # fmt: skip
    return rows


def fp4_loss(procs=8):
    jobs = list(itertools.product(cases.benchmark_cases(), NS, range(3)))
    with Pool(procs) as pool:
        rows = [r for rs in pool.map(_fp4_job, jobs, chunksize=1) for r in rs]
    _write(OUT / "fp4_loss.csv", rows)
    summ = []
    print(f"{'variant':38s}{'n':>7s}{'KL mn':>9s}{'dKL mn':>10s}{'max dKL':>10s}"
          f"{'KL(fp64 fit || fit)':>21s}{'obj gap':>10s}{'max|g|':>9s}{'iters':>7s}{'margin':>9s}")  # fmt: skip
    for vname in list(VARIANTS) + list(STORED):
        for n in NS:
            rs = [r for r in rows if r["variant"] == vname and r["n"] == n]
            ref = {(r["case"], r["seed"]): r["kl"] for r in rows
                   if r["variant"] == "fp64" and r["n"] == n}  # fmt: skip
            d = [r["kl"] - ref[(r["case"], r["seed"])] for r in rs]
            s = dict(
                variant=vname, n=n, kl_mnats=1e3 * np.mean([r["kl"] for r in rs]),
                dkl_mnats=1e3 * np.mean(d), max_dkl_mnats=1e3 * np.max(d),
                kl_to_fp64_fit_mnats=1e3 * np.mean([r["kl_to_fp64_fit"] for r in rs]),
                objective_gap=np.nanmean([r["objective_gap"] for r in rs]),
                max_grad_inf=np.nanmax([r["grad_inf"] for r in rs]),
                mean_iterations=np.mean([r["iterations"] for r in rs]),
                max_margin_error=np.max([r["margin_error"] for r in rs]),
            )  # fmt: skip
            summ.append(s)
            print(f"{vname:38s}{n:7d}{s['kl_mnats']:9.3f}{s['dkl_mnats']:10.4f}"
                  f"{s['max_dkl_mnats']:10.4f}{s['kl_to_fp64_fit_mnats']:21.5f}"
                  f"{s['objective_gap']:10.1e}{s['max_grad_inf']:9.1e}"
                  f"{s['mean_iterations']:7.1f}{s['max_margin_error']:9.1e}")  # fmt: skip
    _write(OUT / "fp4_loss_summary.csv", summ)


# ---- evaluation speed -----------------------------------------------------------------------
def _time(f, min_time=0.3):
    f()
    ts, tot = [], 0.0
    while len(ts) < 3 or tot < min_time:
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
        tot += ts[-1]
    return float(np.median(ts))


def eval_speed():
    warnings.simplefilter("ignore")
    rows = []
    bs = sink4.basis()
    for name in ("clayton", "mixture-II"):
        up, _, _ = _data(name, 10_000, 0)
        f = sink4.fit_data(up, bs)
        c = f.copula
        a = av.Bicop.from_data(np.ascontiguousarray(up))
        t = pv.Bicop.from_data(
            np.asfortranarray(up), controls=pv.FitControlsBicop(family_set=[pv.BicopFamily.tll])
        )
        t0 = time.perf_counter()
        a.hfunc1(np.array([[0.5, 0.5]]))
        build_a = time.perf_counter() - t0
        t0 = time.perf_counter()
        c2 = f.copula
        c2.hfunc1(np.array([[0.5, 0.5]]))
        build_s = time.perf_counter() - t0
        for n in (1000, 100_000):
            u = np.random.default_rng(0).random((n, 2))
            uc, uf = np.ascontiguousarray(u), np.asfortranarray(u)
            for fn in ("pdf", "hfunc1", "hfunc2", "hinv1", "hinv2"):
                rows.append(dict(
                    case=name, n=n, function=fn,
                    sink4_numpy_s=_time(lambda fn=fn: getattr(c, fn)(u)),
                    atoms8_cpp_s=_time(lambda fn=fn: getattr(a, fn)(uc)),
                    tll_cpp_s=_time(lambda fn=fn: getattr(t, fn)(uf)),
                ))  # fmt: skip
            # round-trip error of the inverses
            rows.append(dict(
                case=name, n=n, function="max |hinv1(hfunc1) - v|",
                sink4_numpy_s=float(np.abs(c.hinv1(np.column_stack([u[:, 0], c.hfunc1(u)]))
                                           - u[:, 1]).max()),
                atoms8_cpp_s=float(np.abs(a.hinv1(np.ascontiguousarray(
                    np.column_stack([u[:, 0], a.hfunc1(uc)]))) - u[:, 1]).max()),
                tll_cpp_s=float(np.abs(t.hinv1(np.asfortranarray(
                    np.column_stack([u[:, 0], t.hfunc1(uf)]))) - u[:, 1]).max()),
            ))  # fmt: skip
        g = bs.grid
        rows.append(dict(case=name, n=0, function="h-table build (s)", sink4_numpy_s=build_s,
                         atoms8_cpp_s=build_a))  # fmt: skip
        rows.append(dict(case=name, n=0, function="h-table bytes",
                         sink4_numpy_s=2 * 8 * (g.M + 2) ** 2, atoms8_cpp_s=2.4e6))  # fmt: skip
        rows.append(dict(case=name, n=0, function="parameter bytes (fp64 / 4-bit)",
                         sink4_numpy_s=8 * (bs.Ke**2 + 8), atoms8_cpp_s=8 * 52,
                         tll_cpp_s=8 * 30 * 30))  # fmt: skip
        # exactness of the h-function against quadrature of the model's own density
        from scipy import integrate

        rng = np.random.default_rng(1)
        pts = rng.random((40, 2))
        pts[:10, 0] = pts[:10, 0] * 0.02
        err_s, err_a = 0.0, 0.0
        for u0, v0 in pts:
            ref = integrate.quad(lambda x: c.pdf(np.array([[u0, x]]))[0], 0, v0,
                                 points=[x for x in g.u if x < v0], limit=400)[0]  # fmt: skip
            err_s = max(err_s, abs(ref - c.hfunc1(np.array([[u0, v0]]))[0]))
            ref = integrate.quad(lambda x: a.pdf(np.array([[u0, x]]))[0], 0, v0, limit=400,
                                 epsabs=1e-10)[0]  # fmt: skip
            err_a = max(err_a, abs(ref - a.hfunc1(np.array([[u0, v0]]))[0]))
        rows.append(dict(case=name, n=40, function="max |hfunc1 - quadrature of own pdf|",
                         sink4_numpy_s=err_s, atoms8_cpp_s=err_a))  # fmt: skip
        # fit times on an idle machine, one thread
        for n in NS:
            up, _, _ = _data(name, n, 0)
            uc, uf = np.ascontiguousarray(up), np.asfortranarray(up)
            ctl = pv.FitControlsBicop(family_set=[pv.BicopFamily.tll])
            rows.append(dict(
                case=name, n=n, function="fit (s); sink4 = fixed penalty",
                sink4_numpy_s=_time(lambda up=up: sink4.fit_data(up, bs), 1.0),
                atoms8_cpp_s=_time(lambda uc=uc: av.Bicop.from_data(uc)),
                tll_cpp_s=_time(lambda uf=uf, ctl=ctl: pv.Bicop.from_data(uf, controls=ctl)),
            ))  # fmt: skip
            rows.append(dict(
                case=name, n=n, function="fit (s); sink4 = fit_auto, 6 penalties",
                sink4_numpy_s=_time(lambda up=up: sink4.fit_auto(g.counts(up), bs), 1.0),
            ))  # fmt: skip
            rows.append(dict(case=name, n=n, function="binned counts (s)",
                             sink4_numpy_s=_time(lambda up=up: g.counts(up))))  # fmt: skip
    _write(OUT / "eval_speed.csv", rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    {"kl": kl, "fp4": fp4_loss, "eval": eval_speed}[sys.argv[1]]()
