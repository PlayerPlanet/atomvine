"""Sampling benchmark: atomvine's CPU core against pyvinecopulib.

Every method is fitted on the same data, a random parametric R-vine (``dgp.parametric_vine``)
with 2000 draws; pyvinecopulib is fitted twice, with ``tll`` and with its parametric
families. Timed per (d, n, threads): ``Bicop.simulate`` (d = 2), ``Vinecop.simulate``,
``inverse_rosenblatt``, ``rosenblatt`` and, for atomvine, the h-table build that the first
transform of a fitted model pays. Accuracy rows compare against the Python reference, check
round trips, thread-count determinism and the AVX2/portable kernels, and check the exact
(quadrature) h-functions.

    python benchmarks/sampling.py run --label new --out benchmarks/results/sampling.jsonl
    python benchmarks/sampling.py run --label baseline ...   # in an env with the old code
    python benchmarks/sampling.py report benchmarks/results/sampling.jsonl > .../sampling.md

Calls predicted (from the previous n) to take longer than ``--budget`` seconds are skipped.
With ``--no-pv`` the comparison is skipped and the simpler Gaussian AR(1) DGP is used.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dgp import gaussian_ar1, parametric_vine  # noqa: E402

import atomvine as av  # noqa: E402

NFIT = 2000


def best(f, reps):
    t = float("inf")
    for _ in range(reps):
        s = time.perf_counter()
        f()
        t = min(t, time.perf_counter() - s)
    return t


def has_threads(f) -> bool:
    return "num_threads" in inspect.signature(f).parameters


class Runner:
    def __init__(self, args):
        self.args = args
        self.out = open(args.out, "a")  # noqa: SIM115
        self.est: dict = {}  # (impl, method, d, threads) -> seconds per row from the last n

    def record(self, **kw):
        kw.update(label=self.args.label)
        self.out.write(json.dumps(kw) + "\n")
        self.out.flush()
        print(json.dumps(kw), flush=True)

    def timed(self, impl, method, d, n, threads, f, reps=None, **extra):
        key = (impl, method, d, threads)
        if key in self.est and self.est[key] * n > self.args.budget:
            self.record(
                impl=impl,
                method=method,
                d=d,
                n=n,
                threads=threads,
                seconds=None,
                skipped=f"predicted {self.est[key] * n:.0f} s",
            )
            return None
        reps = reps or (3 if n <= 100_000 else 1)
        f()  # warm-up (tables, JIT)
        t = best(f, reps)
        self.est[key] = t / n
        self.record(impl=impl, method=method, d=d, n=n, threads=threads, seconds=t, **extra)
        return t


def run(args):
    pv = None
    if not args.no_pv:
        import pyvinecopulib as pv

    R = Runner(args)
    nthreads = os.cpu_count() or 1
    threads = sorted(set(args.threads)) if args.threads else sorted({1, nthreads})
    info = dict(
        impl="machine",
        method="info",
        cpu=platform.processor() or platform.machine(),
        cpus=nthreads,
        python=platform.python_version(),
        kernels=av._core.kernel_name(),
    )
    if pv is not None:
        info["pyvinecopulib"] = pv.__version__
    R.record(**info)
    for d in args.dims:
        if pv is not None:
            u = parametric_vine(d, seed=0).sample(NFIT, 1)
        else:  # --no-pv fallback: the benchmark's parametric vine needs pyvinecopulib
            u = gaussian_ar1(d, 0.6).sample(NFIT, 1)
        v = av.Vinecop.from_data(u)
        fits = {"atomvine": v}
        if pv is not None:
            fam = pv.families if hasattr(pv, "families") else pv
            for name, fs in (("pv-tll", [fam.tll]), ("pv-parametric", fam.parametric)):
                ctl = pv.FitControlsVinecop(family_set=fs, num_threads=nthreads)
                fits[name] = pv.Vinecop.from_data(u, controls=ctl)
        new_api = has_threads(av.Vinecop.inverse_rosenblatt)
        # Table build: the first transform of a freshly loaded model.
        for th in threads if new_api else [1]:

            def first(th=th, v=v, d=d, new_api=new_api):
                fresh = av.Vinecop.from_dict(v.to_dict())
                w = np.full((4, d), 0.5)
                if new_api:
                    fresh.inverse_rosenblatt(w, num_threads=th)
                else:
                    fresh.inverse_rosenblatt(w)

            R.record(
                impl="atomvine", method="table_build", d=d, n=0, threads=th, seconds=best(first, 3)
            )
        if d == 2:
            b = v.get_pair_copula(0, 0)
            for n in args.ns:
                for th in threads if has_threads(av.Bicop.simulate) else [1]:
                    if has_threads(av.Bicop.simulate):
                        R.timed(
                            "atomvine",
                            "bicop_simulate",
                            d,
                            n,
                            th,
                            lambda n=n, th=th, b=b: b.simulate(n, seeds=[1], num_threads=th),
                        )
                    else:
                        R.timed(
                            "atomvine",
                            "bicop_simulate",
                            d,
                            n,
                            th,
                            lambda n=n, b=b: b.simulate(n, seeds=[1]),
                        )
                if pv is not None:
                    for name in ("pv-tll", "pv-parametric"):
                        pb = fits[name].get_pair_copula(0, 0)
                        R.timed(
                            name,
                            "bicop_simulate",
                            d,
                            n,
                            1,
                            lambda n=n, pb=pb: pb.simulate(n, seeds=[1]),
                        )
        for n in args.ns:
            w = np.random.default_rng(n + d).random((n, d))
            wf = np.asfortranarray(w)
            for th in threads if new_api else [1]:
                kw = {"num_threads": th} if new_api else {}
                R.timed(
                    "atomvine",
                    "simulate",
                    d,
                    n,
                    th,
                    lambda n=n, kw=kw, v=v: v.simulate(n, seeds=[1], **kw),
                )
                R.timed(
                    "atomvine",
                    "inverse_rosenblatt",
                    d,
                    n,
                    th,
                    lambda w=w, kw=kw, v=v: v.inverse_rosenblatt(w, **kw),
                )
                R.timed(
                    "atomvine",
                    "rosenblatt",
                    d,
                    n,
                    th,
                    lambda w=w, kw=kw, v=v: v.rosenblatt(w, **kw),
                )
            if pv is not None:
                for name in ("pv-tll", "pv-parametric"):
                    pvv = fits[name]
                    for th in threads:
                        R.timed(
                            name,
                            "simulate",
                            d,
                            n,
                            th,
                            lambda n=n, th=th, pvv=pvv: pvv.simulate(n, num_threads=th, seeds=[1]),
                        )
                        R.timed(
                            name,
                            "inverse_rosenblatt",
                            d,
                            n,
                            th,
                            lambda pvv=pvv, th=th, wf=wf: pvv.inverse_rosenblatt(
                                wf, num_threads=th
                            ),
                        )
                        R.timed(
                            name,
                            "rosenblatt",
                            d,
                            n,
                            th,
                            lambda pvv=pvv, th=th, wf=wf: pvv.rosenblatt(wf, num_threads=th),
                        )
        if args.save_outputs:
            w = np.random.default_rng(12345).random((20_000, d))
            Path(args.save_outputs).mkdir(parents=True, exist_ok=True)
            np.savez(
                Path(args.save_outputs) / f"{args.label}_d{d}.npz",
                w=w,
                x=v.inverse_rosenblatt(w),
                dict=json.dumps(v.to_dict()),
            )
        if new_api:
            accuracy(R, v, d, threads)


def accuracy(R, v, d, threads):
    """Errors against the reference, round trips, determinism and the exact h-functions."""
    from atomvine._core import kernel_name, set_kernels

    from atomvine._vinecop import _Sampler

    def record(what, err):
        R.record(impl="atomvine", method="accuracy", d=d, what=what, max_abs=float(err))

    w = np.random.default_rng(7).random((20_000, d))
    x = v.inverse_rosenblatt(w, num_threads=1)
    fwd = v.rosenblatt(w, num_threads=1)
    ref = _Sampler(v)
    record("core vs python reference (inverse)", np.abs(x - ref.inverse(w)).max())
    record("core vs python reference (rosenblatt)", np.abs(fwd - ref.forward(w)).max())
    record("rosenblatt(inverse(w)) - w", np.abs(v.rosenblatt(x, num_threads=1) - w).max())
    # The reverse round trip is checked on model samples (x from simulate): an arbitrary
    # independent w can map to a clamped conditional CDF of 1e-10 in the forward pass, which
    # loses information by construction.
    xs = v.simulate(20_000, seeds=[3], num_threads=1)
    record(
        "inverse(rosenblatt(x)) - x (sample)",
        np.abs(v.inverse_rosenblatt(v.rosenblatt(xs, num_threads=1), num_threads=1) - xs).max(),
    )
    # Results must not depend on the number of threads.
    if len(threads) > 1:
        t1, t2 = threads[0], threads[-1]
        record(
            f"threads {t1}T vs {t2}T (inverse)",
            np.abs(v.inverse_rosenblatt(w, num_threads=t2) - x).max(),
        )
        record(
            f"threads {t1}T vs {t2}T (rosenblatt)",
            np.abs(v.rosenblatt(w, num_threads=t2) - fwd).max(),
        )
        nsim = 20_000
        s1 = v.simulate(nsim, seeds=[11], num_threads=t1)
        s2 = v.simulate(nsim, seeds=[11], num_threads=t2)
        record(f"threads {t1}T vs {t2}T (simulate)", np.abs(s2 - s1).max())
        a1 = v.sample(nsim, seeds=[12], num_threads=t1)
        a2 = v.sample(nsim, seeds=[12], num_threads=t2)
        record(f"threads {t1}T vs {t2}T (sample)", np.abs(a2 - a1).max())
    # AVX2 and portable kernels agree to rounding.
    default = kernel_name()
    if default == "avx2" and set_kernels("generic"):
        try:
            xg = v.inverse_rosenblatt(w, num_threads=1)
            fg = v.rosenblatt(w, num_threads=1)
        finally:
            set_kernels(default)
        record("avx2 vs generic (inverse)", np.abs(xg - x).max())
        record("avx2 vs generic (rosenblatt)", np.abs(fg - fwd).max())
    if d == 2:
        b = v.get_pair_copula(0, 0)._inner if hasattr(v.get_pair_copula(0, 0), "_inner") else None
        b = b or v.get_pair_copula(0, 0)
        rng = np.random.default_rng(8)
        c, p = rng.random(4000), rng.random(4000)
        y = b.hinv1(np.column_stack([c, p]))
        h = b.hfunc1(np.column_stack([c, y]), method="exact")
        record("hfunc1_exact(hinv1(p)) - p", np.abs(h - p).max())


def report(args):
    rows = [json.loads(line) for p in args.files for line in open(p)]
    timing = [r for r in rows if r.get("seconds") is not None and r["method"] not in ("info",)]
    print("# Sampling benchmark\n")
    for r in rows:
        if r["method"] == "info":
            print(
                "- " + ", ".join(f"{k}: {v}" for k, v in r.items() if k not in ("impl", "method"))
            )
    print()
    key = {}
    for r in timing:
        if r["method"] in ("accuracy",):
            continue
        key[(r["label"], r["impl"], r["method"], r["d"], r["n"], r["threads"])] = r["seconds"]
    ds = sorted({k[3] for k in key})
    ns = sorted({k[4] for k in key if k[4]})
    labels = list(dict.fromkeys(k[0] for k in key))
    labels.sort(key=lambda lab: (lab != "baseline", lab))
    print("## Table build (first transform of a loaded model), seconds\n")
    print("The old code has no thread option and builds with all cores; its column is under 1T.")
    print("Calls predicted to exceed the budget are skipped (shown as `-`).\n")
    tb_cols = []
    for lab in labels:
        ths = sorted({k[5] for k in key if k[0] == lab and k[2] == "table_build"})
        tb_cols.extend((lab, th) for th in ths)
    if tb_cols:
        print("| d | " + " | ".join(f"{lab} {th}T" for lab, th in tb_cols) + " |")
        print("|---" * (len(tb_cols) + 1) + "|")
        for d in ds:
            cells = [key.get((lab, "atomvine", "table_build", d, 0, th)) for lab, th in tb_cols]
            if all(c is None for c in cells):
                continue
            print(f"| {d} | " + " | ".join(fmt(c) for c in cells) + " |")
    impl_order = ("atomvine", "pv-tll", "pv-parametric")
    for method in ("inverse_rosenblatt", "rosenblatt", "simulate", "bicop_simulate"):
        present = []
        for lab in labels:
            for impl in impl_order:
                ths = sorted({k[5] for k in key if k[0] == lab and k[1] == impl and k[2] == method})
                present.extend((lab, impl, th) for th in ths)
        if not present:
            continue
        print(f"\n## {method}, seconds\n")
        head = [
            f"{'old ' if lab == 'baseline' else ''}{impl}" + (f" {th}T" if th else "")
            for lab, impl, th in present
        ]
        print("| d | n | " + " | ".join(head) + " |")
        print("|---|---" + "|---" * len(present) + "|")
        for d in ds:
            for n in ns:
                cells = [key.get((lab, impl, method, d, n, th)) for lab, impl, th in present]
                if all(c is None for c in cells):
                    continue
                print(f"| {d} | {n:.0e} | " + " | ".join(fmt(c) for c in cells) + " |")
    acc = [r for r in rows if r["method"] == "accuracy"]
    if acc:
        print("\n## Accuracy\n")
        print("| impl | d | what | max abs | 99.9% | median |")
        print("|---|---|---|---|---|---|")
        for r in acc:
            print(
                f"| {r['impl']} | {r['d']} | {r['what']} | {r['max_abs']:.1e} | "
                f"{fmt_e(r.get('q999'))} | {fmt_e(r.get('median'))} |"
            )


def fmt(x):
    if x is None:
        return "-"
    return f"{x:.3g}" if x >= 1e-3 else f"{x * 1e3:.2g} ms"


def fmt_e(x):
    return "-" if x is None else f"{x:.1e}"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", default="new")
    r.add_argument("--out", default="benchmarks/out/sampling.jsonl")
    r.add_argument("--dims", type=int, nargs="+", default=[2, 5, 10, 20])
    r.add_argument(
        "--ns", type=lambda s: int(float(s)), nargs="+", default=[10_000, 100_000, 1_000_000]
    )
    r.add_argument(
        "--budget", type=float, default=60.0, help="skip calls predicted to take longer (s)"
    )
    r.add_argument("--no-pv", action="store_true", help="skip the pyvinecopulib comparison")
    r.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=None,
        help="thread counts for atomvine and pyvinecopulib (default: 1 and all CPUs)",
    )
    r.add_argument("--save-outputs", default=None)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    args = ap.parse_args()
    if args.cmd == "run":
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        run(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
