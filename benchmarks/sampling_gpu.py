"""GPU sampling benchmark: batched VineSampler (CUDA/Triton) against the CPU core.

Fits an ATOMS8 vine to 2000 draws of ``dgp.parametric_vine(d)`` for d in {2, 5, 10, 20},
then times ``inverse_rosenblatt``, ``rosenblatt`` and ``simulate`` on the CPU core and on
CUDA in float64 and float32, for ``n`` up to 1e6. Accuracy rows compare GPU outputs with
the CPU core (max, 99.9% quantile, median); batch rows run 16 same-structure parameter
perturbations at once (bootstrap/scenario batch). Setup rows time table export + device
copy + guide construction on a fresh model.

    python benchmarks/sampling_gpu.py run \
        --out benchmarks/results/sampling_gpu.jsonl
    python benchmarks/sampling_gpu.py report benchmarks/results/sampling_gpu.jsonl \
        > benchmarks/results/sampling_gpu.md

Calls predicted to take longer than ``--budget`` seconds on a host are skipped. The
script needs CUDA and ``pyvinecopulib`` (for the DGP only). Use ``--threads 4`` on a
shared machine to keep CPU load modest.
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dgp import parametric_vine  # noqa: E402

import atomvine as av  # noqa: E402
from atomvine.torch import VineSampler  # noqa: E402

NFIT = 2000


def best(f, reps):
    t = float("inf")
    for _ in range(reps):
        s = time.perf_counter()
        f()
        t = min(t, time.perf_counter() - s)
    return t


def sync():
    torch.cuda.synchronize()


class Runner:
    def __init__(self, args):
        self.args = args
        self.out = open(args.out, "a")  # noqa: SIM115
        self.est: dict = {}  # (impl, method, d, threads) -> seconds per row from last n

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
        f()
        t = best(f, reps)
        self.est[key] = t / n
        self.record(
            impl=impl,
            method=method,
            d=d,
            n=n,
            threads=threads,
            seconds=t,
            rows_per_s=n / t if t > 0 else None,
            **extra,
        )
        return t


def _perturbed_vines(vine, K, seed=3):
    """K copies of one fitted vine with perturbed ATOMS8 parameters (same structure)."""
    d = vine.to_dict()
    rng = np.random.default_rng(seed)
    vines = [vine]
    for _ in range(K - 1):
        dd = {**d, "trees": [[dict(e) for e in t] for t in d["trees"]]}
        for t in dd["trees"]:
            for e in t:
                pc = e["pair_copula"]
                if any(pc["parameters"]):
                    th = np.asarray(pc["parameters"]) * (1 + 0.1 * rng.standard_normal(52))
                    e["pair_copula"] = av.Bicop(th).to_dict()
        vines.append(av.Vinecop.from_dict(dd))
    return vines


def accuracy(R, s, v, w, impl, d, k=0):
    ref_x = v.inverse_rosenblatt(w, num_threads=1)
    ref_u = v.rosenblatt(ref_x, num_threads=1)
    gx = s.inverse_rosenblatt(w).cpu().numpy()
    e = np.abs(gx - ref_x)
    R.record(
        impl=impl,
        method="accuracy",
        d=d,
        n=len(w),
        threads=0,
        what="inverse vs CPU",
        max_abs=float(e.max()),
        q999=float(np.quantile(e, 0.999)),
        median=float(np.median(e)),
        k=k or None,
    )
    gu = s.rosenblatt(ref_x).cpu().numpy()
    e = np.abs(gu - ref_u)
    R.record(
        impl=impl,
        method="accuracy",
        d=d,
        n=len(w),
        threads=0,
        what="rosenblatt vs CPU",
        max_abs=float(e.max()),
        q999=float(np.quantile(e, 0.999)),
        median=float(np.median(e)),
        k=k or None,
    )
    rt = s.rosenblatt(s.inverse_rosenblatt(w)).cpu().numpy()
    e = np.abs(rt - w)
    R.record(
        impl=impl,
        method="accuracy",
        d=d,
        n=len(w),
        threads=0,
        what="GPU rosenblatt(inverse(w)) - w",
        max_abs=float(e.max()),
        q999=float(np.quantile(e, 0.999)),
        median=float(np.median(e)),
        k=k or None,
    )


def run(args):
    if not torch.cuda.is_available():
        raise SystemExit("sampling_gpu.py needs a CUDA device")
    import triton

    R = Runner(args)
    cpu_threads = args.threads
    R.record(
        impl="machine",
        method="info",
        cpu=platform.processor() or platform.machine(),
        cpus=os.cpu_count(),
        python=platform.python_version(),
        kernels=av._core.kernel_name(),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        capability=list(torch.cuda.get_device_capability()),
        command=" ".join(sys.argv),
    )
    fits = {}
    for d in args.dims:
        u = parametric_vine(d, seed=0).sample(NFIT, 1)
        t0 = time.perf_counter()
        v = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(num_threads=cpu_threads))
        fits[d] = v
        R.record(
            impl="atomvine",
            method="fit",
            d=d,
            n=NFIT,
            threads=cpu_threads,
            seconds=time.perf_counter() - t0,
        )

        def cpu_tables(v=v, d=d):
            fresh = av.Vinecop.from_dict(v.to_dict())
            fresh.inverse_rosenblatt(np.full((4, d), 0.5), num_threads=cpu_threads)

        R.record(
            impl="atomvine",
            method="table_build",
            d=d,
            n=0,
            threads=cpu_threads,
            seconds=best(cpu_tables, 3),
        )

        samplers = {}
        for dt_name, dt in (("gpu-fp64", torch.float64), ("gpu-fp32", torch.float32)):
            t0 = time.perf_counter()
            fresh = av.Vinecop.from_dict(v.to_dict())
            s0 = VineSampler(fresh, device="cuda", dtype=dt, num_threads=cpu_threads)
            sync()
            R.record(
                impl=dt_name,
                method="setup",
                d=d,
                n=0,
                threads=cpu_threads,
                seconds=time.perf_counter() - t0,
                table_mb=s0.table_bytes / 1e6,
                guide_mb=s0.guide_bytes / 1e6,
            )
            del fresh, s0
            torch.cuda.empty_cache()

            s = VineSampler(v, device="cuda", dtype=dt, num_threads=cpu_threads)
            wt_small = torch.as_tensor(
                np.random.default_rng(0).random((2, d)), device="cuda", dtype=dt
            )
            s.inverse_rosenblatt(wt_small)
            s.rosenblatt(wt_small)
            s.simulate(2)
            sync()
            samplers[dt_name] = s

        for n in args.ns:
            w = np.random.default_rng(n + d).random((n, d))
            kw = {"num_threads": cpu_threads}
            out: dict = {}

            def cpu_inv(w=w, kw=kw, out=out, v=v):
                out["x"] = v.inverse_rosenblatt(w, **kw)

            t_inv = R.timed("atomvine", "inverse_rosenblatt", d, n, cpu_threads, cpu_inv)
            R.timed(
                "atomvine",
                "simulate",
                d,
                n,
                cpu_threads,
                lambda n=n, kw=kw, v=v: v.simulate(n, seeds=[1], **kw),
            )
            if t_inv is not None:
                x = out["x"]
                R.timed(
                    "atomvine",
                    "rosenblatt",
                    d,
                    n,
                    cpu_threads,
                    lambda x=x, kw=kw, v=v: v.rosenblatt(x, **kw),
                )
            for dt_name, dt in (("gpu-fp64", torch.float64), ("gpu-fp32", torch.float32)):
                s = samplers[dt_name]
                wt = torch.as_tensor(w, device="cuda", dtype=dt)
                gen = torch.Generator("cuda").manual_seed(0)
                R.timed(
                    dt_name,
                    "inverse_rosenblatt",
                    d,
                    n,
                    0,
                    lambda s=s, wt=wt: (s.inverse_rosenblatt(wt), sync()),
                )
                R.timed(
                    dt_name,
                    "rosenblatt",
                    d,
                    n,
                    0,
                    lambda s=s, wt=wt: (s.rosenblatt(wt), sync()),
                )
                R.timed(
                    dt_name,
                    "simulate",
                    d,
                    n,
                    0,
                    lambda s=s, n=n, gen=gen: (s.simulate(n, generator=gen), sync()),
                )
                R.timed(
                    dt_name,
                    "inverse_rosenblatt_host",
                    d,
                    n,
                    0,
                    lambda s=s, w=w: s.inverse_rosenblatt(w).cpu().numpy(),
                )
        w_acc = np.random.default_rng(7).random((args.accuracy_n, d))
        for dt_name in ("gpu-fp64", "gpu-fp32"):
            accuracy(R, samplers[dt_name], v, w_acc, dt_name, d)
        del samplers
        torch.cuda.empty_cache()

    # ---- batch: many same-structure models at once -----------------------------------
    if args.batch_k > 0 and args.batch_d in fits:
        d = args.batch_d
        K = args.batch_k
        n = args.batch_n
        v = fits[d]
        t0 = time.perf_counter()
        vines = _perturbed_vines(v, K)
        R.record(
            impl="atomvine",
            method="batch_build",
            d=d,
            k=K,
            n=0,
            threads=cpu_threads,
            seconds=time.perf_counter() - t0,
        )
        wb = np.random.default_rng(99).random((K, n, d))
        cpu_x = [None] * K

        def cpu_batch():
            for k, vk in enumerate(vines):
                cpu_x[k] = vk.inverse_rosenblatt(wb[k], num_threads=cpu_threads)

        R.timed("atomvine", "batch_inverse_rosenblatt", d, n, cpu_threads, cpu_batch, reps=1, k=K)
        ref0 = cpu_x[0] if cpu_x[0] is not None else vines[0].inverse_rosenblatt(wb[0])
        for dt_name, dt in (("gpu-fp64", torch.float64), ("gpu-fp32", torch.float32)):
            t0 = time.perf_counter()
            s = VineSampler(vines, device="cuda", dtype=dt, num_threads=cpu_threads)
            sync()
            R.record(
                impl=dt_name,
                method="batch_setup",
                d=d,
                k=K,
                n=0,
                threads=cpu_threads,
                seconds=time.perf_counter() - t0,
                table_mb=s.table_bytes / 1e6,
                guide_mb=s.guide_bytes / 1e6,
            )
            wbt = torch.as_tensor(wb, device="cuda", dtype=dt)
            s.inverse_rosenblatt(wbt[:, :2, :])
            sync()
            gen = torch.Generator("cuda").manual_seed(0)
            t = R.timed(
                dt_name,
                "batch_inverse_rosenblatt",
                d,
                n,
                0,
                lambda s=s, wbt=wbt: (s.inverse_rosenblatt(wbt), sync()),
                reps=1,
                k=K,
            )
            if t is not None:
                R.record(
                    impl=dt_name,
                    method="batch_seconds_per_model",
                    d=d,
                    k=K,
                    n=n,
                    threads=0,
                    seconds=t / K,
                )
            R.timed(
                dt_name,
                "batch_simulate",
                d,
                n,
                0,
                lambda s=s, n=n, gen=gen: (s.simulate(n, generator=gen), sync()),
                reps=1,
                k=K,
            )
            gx = s.inverse_rosenblatt(wbt).cpu().numpy()[0]
            err = np.abs(gx - ref0)
            R.record(
                impl=dt_name,
                method="accuracy",
                d=d,
                k=K,
                n=n,
                threads=0,
                what="batch slice 0 inverse vs CPU",
                max_abs=float(err.max()),
                q999=float(np.quantile(err, 0.999)),
                median=float(np.median(err)),
            )
            del s
            torch.cuda.empty_cache()


def fmt(x):
    if x is None:
        return "-"
    return f"{x:.3g}" if x >= 1e-3 else f"{x * 1e3:.2g} ms"


def cell(sec, n):
    if sec is None:
        return "-"
    s = fmt(sec)
    if n and sec > 0:
        s += f" ({n / sec / 1e6:.2g} M/s)"
    return s


def fmt_e(x):
    return "-" if x is None else f"{x:.1e}"


def report(args):
    rows = [json.loads(line) for p in args.files for line in open(p)]
    print("# Fast sampling benchmark: CPU vs CUDA (Triton)\n")
    for r in rows:
        if r["method"] == "info":
            print(
                "- "
                + ", ".join(
                    f"{k}: {v}" for k, v in r.items() if k not in ("impl", "method", "command")
                )
            )
    print()
    fits = [r for r in rows if r["method"] == "fit"]
    if fits:
        print("Fit times (2000 draws) and CPU table build, seconds\n")
        print("| d | fit (4T) | table build (4T) |")
        print("|---|---|---|")
        for d in sorted({r["d"] for r in fits}):
            ft = next((r["seconds"] for r in fits if r["d"] == d), None)
            tb = next(
                (r["seconds"] for r in rows if r["method"] == "table_build" and r["d"] == d),
                None,
            )
            print(f"| {d} | {fmt(ft)} | {fmt(tb)} |")
        print()
    setups = [r for r in rows if r["method"] == "setup"]
    if setups:
        print(
            "GPU setup on a fresh model (h-table build + export + device copy + guide), seconds\n"
        )
        print("| d | impl | seconds | table MB | guide MB |")
        print("|---|---|---|---|---|")
        for r in setups:
            print(
                f"| {r['d']} | {r['impl']} | {fmt(r['seconds'])} | "
                f"{r.get('table_mb', 0):.1f} | {r.get('guide_mb', 0):.1f} |"
            )
        print()
    timing = [r for r in rows if r.get("seconds") is not None and r["method"] not in ("accuracy",)]
    key = {(r["impl"], r["method"], r["d"], r["n"], r.get("k", 1)): r["seconds"] for r in timing}
    impls = ["atomvine", "gpu-fp64", "gpu-fp32"]
    for method in (
        "inverse_rosenblatt",
        "rosenblatt",
        "simulate",
        "inverse_rosenblatt_host",
    ):
        present = [i for i in impls if any(k[0] == i and k[1] == method for k in key)]
        if not present:
            continue
        print(f"\n## {method}, seconds (million rows/s)\n")
        print("| d | n | " + " | ".join(present) + " |")
        print("|---|---" + "|---" * len(present) + "|")
        for d in sorted({k[2] for k in key if k[1] == method}):
            for n in sorted({k[3] for k in key if k[1] == method and k[2] == d}):
                cells = [cell(key.get((i, method, d, n, 1)), n) for i in present]
                print(f"| {d} | {n:.0e} | " + " | ".join(cells) + " |")
    acc = [r for r in rows if r["method"] == "accuracy"]
    if acc:
        print("\n## Accuracy vs CPU core\n")
        print("| d | n | impl | what | max abs | 99.9% | median |")
        print("|---|---|---|---|---|---|---|")
        for r in acc:
            what = r["what"]
            if r.get("k"):
                what += f" (k={r['k']})"
            print(
                f"| {r['d']} | {r.get('n', 0):.0e} | {r['impl']} | {what} | "
                f"{r['max_abs']:.1e} | {fmt_e(r.get('q999'))} | "
                f"{fmt_e(r.get('median'))} |"
            )
    batches = [r for r in rows if r["method"].startswith("batch")]
    if batches:
        print("\n## Batch of same-structure models (bootstrap / scenario batch)\n")
        print(
            "| d | k | n | setup fp64 | setup fp32 | CPU 4T inv | GPU fp64 inv | "
            "GPU fp32 inv | fp64 ms/model | fp32 ms/model |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|")
        keys = sorted({(r["d"], r.get("k", 1), r.get("n", 0)) for r in batches if r.get("n", 0)})
        for d, k, n in keys:

            def find(impl, method, d=d, k=k, n=n):
                for r in batches:
                    if (
                        r["d"] == d
                        and r.get("k") == k
                        and r["method"] == method
                        and (method.endswith("setup") or r.get("n") == n)
                        and r["impl"] == impl
                    ):
                        return r["seconds"]
                return None

            def per_model(impl, d=d, k=k, n=n):
                for r in batches:
                    if (
                        r["d"] == d
                        and r.get("k") == k
                        and r.get("n") == n
                        and r["method"] == "batch_seconds_per_model"
                        and r["impl"] == impl
                    ):
                        return f"{r['seconds'] * 1e3:.1f} ms"
                t = find(impl, "batch_inverse_rosenblatt")
                return "-" if t is None else f"{t / k * 1e3:.1f} ms"

            print(
                f"| {d} | {k} | {n:.0e} | {fmt(find('gpu-fp64', 'batch_setup'))} | "
                f"{fmt(find('gpu-fp32', 'batch_setup'))} | "
                f"{cell(find('atomvine', 'batch_inverse_rosenblatt'), k * n)} | "
                f"{cell(find('gpu-fp64', 'batch_inverse_rosenblatt'), k * n)} | "
                f"{cell(find('gpu-fp32', 'batch_inverse_rosenblatt'), k * n)} | "
                f"{per_model('gpu-fp64')} | {per_model('gpu-fp32')} |"
            )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", default="gpu")
    r.add_argument("--out", default="benchmarks/out/sampling_gpu.jsonl")
    r.add_argument("--dims", type=int, nargs="+", default=[2, 5, 10, 20])
    r.add_argument(
        "--ns", type=lambda s: int(float(s)), nargs="+", default=[10_000, 100_000, 1_000_000]
    )
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--budget", type=float, default=30.0)
    r.add_argument("--accuracy-n", type=int, default=50_000)
    r.add_argument("--batch-k", type=int, default=16)
    r.add_argument("--batch-d", type=int, default=10)
    r.add_argument("--batch-n", type=int, default=100_000)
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
