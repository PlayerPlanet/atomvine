"""Sampling benchmark: atomvine (CPU core, torch/Triton on a GPU) against pyvinecopulib.

Every method is fitted on the same data, a random parametric R-vine (``dgp.parametric_vine``)
with 2000 draws; pyvinecopulib is fitted twice, with ``tll`` and with its parametric
families. Timed per (d, n, threads): ``Bicop.simulate`` (d = 2), ``Vinecop.simulate``,
``inverse_rosenblatt``, ``rosenblatt`` and, for atomvine, the h-table build that the first
transform of a fitted model pays. Accuracy rows compare against the CPU core and the exact
(quadrature) h-functions.

    python benchmarks/sampling.py run --label new --out benchmarks/results/sampling.jsonl
    python benchmarks/sampling.py run --label baseline ...   # in an env with the old code
    python benchmarks/sampling.py report benchmarks/results/sampling.jsonl > .../sampling.md

Calls predicted (from the previous n) to take longer than ``--budget`` seconds are skipped.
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

from dgp import parametric_vine  # noqa: E402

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
    import pyvinecopulib as pv

    R = Runner(args)
    nthreads = os.cpu_count() or 1
    threads = sorted({1, nthreads})
    R.record(
        impl="machine",
        method="info",
        cpu=platform.processor() or platform.machine(),
        cpus=nthreads,
        python=platform.python_version(),
        pyvinecopulib=pv.__version__,
        kernels=av._core.kernel_name(),
    )
    gpu = None
    if args.gpu:
        import torch

        if torch.cuda.is_available():
            gpu = torch
            R.record(
                impl="machine",
                method="gpu",
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
            )
    for d in args.dims:
        u = parametric_vine(d, seed=0).sample(NFIT, 1)
        v = av.Vinecop.from_data(u)
        fits = {"atomvine": v}
        if not args.no_pv:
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
                if not args.no_pv:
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
            x = None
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
                if x is None and n <= 100_000:
                    x = v.inverse_rosenblatt(w, **kw)
                if x is not None:
                    R.timed(
                        "atomvine",
                        "rosenblatt",
                        d,
                        n,
                        th,
                        lambda x=x, kw=kw, v=v: v.rosenblatt(x, **kw),
                    )
            if not args.no_pv:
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
            if gpu is not None:
                run_gpu(R, gpu, v, d, n, w)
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
            accuracy(R, v, d, gpu)


def run_gpu(R, torch, v, d, n, w):
    from atomvine.torch import VineSampler

    def sync():
        torch.cuda.synchronize()

    for name, dt in (("gpu-fp64", torch.float64), ("gpu-fp32", torch.float32)):
        t0 = time.perf_counter()
        s = VineSampler(v, device="cuda", dtype=dt)
        sync()
        R.record(
            impl=name,
            method="setup",
            d=d,
            n=0,
            threads=0,
            seconds=time.perf_counter() - t0,
            table_mb=s.table_bytes / 1e6,
        )
        wt = torch.as_tensor(w, device="cuda", dtype=dt)
        g = torch.Generator("cuda").manual_seed(0)

        def inv(s=s, wt=wt):
            s.inverse_rosenblatt(wt)
            sync()

        def fwd(s=s, wt=wt):
            s.rosenblatt(wt)
            sync()

        def sim(s=s, n=n, g=g):
            s.simulate(n, generator=g)
            sync()

        def host(s=s, w=w):  # numpy in, numpy out
            s.inverse_rosenblatt(w).cpu().numpy()

        R.timed(name, "inverse_rosenblatt", d, n, 0, inv)
        R.timed(name, "rosenblatt", d, n, 0, fwd)
        R.timed(name, "simulate", d, n, 0, sim)
        R.timed(name, "inverse_rosenblatt_host", d, n, 0, host)
        del s
        torch.cuda.empty_cache()


def accuracy(R, v, d, gpu):
    """Errors against the CPU core, the Python reference and the exact h-functions."""
    from atomvine._vinecop import _Sampler

    w = np.random.default_rng(7).random((20_000, d))
    x = v.inverse_rosenblatt(w)
    ref = _Sampler(v)
    R.record(
        impl="atomvine",
        method="accuracy",
        d=d,
        what="core vs python reference (inverse)",
        max_abs=float(np.abs(x - ref.inverse(w)).max()),
    )
    R.record(
        impl="atomvine",
        method="accuracy",
        d=d,
        what="rosenblatt(inverse(w)) - w",
        max_abs=float(np.abs(v.rosenblatt(x) - w).max()),
    )
    if d == 2:
        b = v.get_pair_copula(0, 0)._inner if hasattr(v.get_pair_copula(0, 0), "_inner") else None
        b = b or v.get_pair_copula(0, 0)
        rng = np.random.default_rng(8)
        c, p = rng.random(4000), rng.random(4000)
        y = b.hinv1(np.column_stack([c, p]))
        h = b.hfunc1(np.column_stack([c, y]), method="exact")
        R.record(
            impl="atomvine",
            method="accuracy",
            d=d,
            what="hfunc1_exact(hinv1(p)) - p",
            max_abs=float(np.abs(h - p).max()),
        )
    if gpu is not None:
        from atomvine.torch import VineSampler

        for name, dt in (("gpu-fp64", gpu.float64), ("gpu-fp32", gpu.float32)):
            s = VineSampler(v, device="cuda", dtype=dt)
            e = np.abs(s.inverse_rosenblatt(w).cpu().numpy() - x)
            R.record(
                impl=name,
                method="accuracy",
                d=d,
                what="vs CPU core (inverse)",
                max_abs=float(e.max()),
                q999=float(np.quantile(e, 0.999)),
                median=float(np.median(e)),
            )
            del s


def report(args):
    rows = [json.loads(line) for p in args.files for line in open(p)]
    timing = [r for r in rows if r.get("seconds") is not None and r["method"] not in ("info",)]
    print("# Sampling benchmark\n")
    for r in rows:
        if r["method"] in ("info", "gpu"):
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
    print("## Table build (first transform of a loaded model), seconds\n")
    print(
        "| d | "
        + " | ".join(f"{lab} {th}T" for lab in ("baseline", "new") for th in (1, 10))
        + " |"
    )
    print("|---" * 5 + "|")
    for d in ds:
        cells = [
            key.get((lab, "atomvine", "table_build", d, 0, th))
            for lab in ("baseline", "new")
            for th in (1, 10)
        ]
        print(f"| {d} | " + " | ".join(fmt(c) for c in cells) + " |")
    for method in ("inverse_rosenblatt", "rosenblatt", "simulate", "bicop_simulate"):
        impls = [
            ("baseline", "atomvine", 1),
            ("new", "atomvine", 1),
            ("new", "atomvine", 10),
            ("new", "pv-tll", 1),
            ("new", "pv-tll", 10),
            ("new", "pv-parametric", 1),
            ("new", "pv-parametric", 10),
            ("new", "gpu-fp64", 0),
            ("new", "gpu-fp32", 0),
        ]
        present = [
            i for i in impls if any(k[:3] == (i[0], i[1], method) and k[5] == i[2] for k in key)
        ]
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
    r.add_argument("--gpu", action="store_true")
    r.add_argument("--no-pv", action="store_true")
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
