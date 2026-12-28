"""Batched GPU selection and differentiable torch operation benchmarks.

Measures, on a CUDA device when available:

1. Full-depth R-vine selection on Gaussian AR(1) data for d in {5, 10, 20} and
   n in {1e3, 1e4, 1e5}: ``atomvine.gpu.GpuSelector`` on CUDA, the same selector
   on CPU (the torch CPU fallback), and the C++ reference
   ``Vinecop.from_data``.  It also records edge-set agreement, independence
   decisions and parameter / log-density parity against the C++ reference.
2. Differentiable ``atomvine.torch`` pair and vine operations on CPU and CUDA:
   pair log-density and gradients, h-functions and inverses, vine log-density
   and log-likelihood gradients, and the Rosenblatt transforms.

Usage:
  python benchmarks/gpu_backend.py --out benchmarks/results/gpu_backend.jsonl
  python benchmarks/gpu_backend.py --suite selection --quick
  python benchmarks/gpu_backend.py --report benchmarks/results/gpu_backend.jsonl

Requires PyTorch; CUDA rows are omitted if no GPU is available.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np

import atomvine as av
from atomvine.gpu import GpuSelector

try:
    import torch
except ImportError as exc:  # pragma: no cover - benchmark needs torch
    raise SystemExit("install PyTorch (pip install 'atomvine[gpu]') to run this benchmark") from exc

SELECTION_CASES = [(d, n) for d in (5, 10, 20) for n in (1_000, 10_000, 100_000)]
QUICK_SELECTION = [(5, 1_000), (10, 10_000), (20, 10_000)]
RHO = 0.5
TRAIN_ROWS = 5_000


def ar1(n: int, d: int, rho: float = RHO, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = np.empty((n, d))
    z[:, 0] = rng.standard_normal(n)
    for j in range(1, d):
        z[:, j] = rho * z[:, j - 1] + np.sqrt(1.0 - rho**2) * rng.standard_normal(n)
    return av.to_pseudo_obs(z)


def machine() -> dict:
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    info = {
        "host": platform.node(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "atomvine": av.__version__,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": None,
        "gpu_driver": None,
        "gpu_memory_gb": None,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        )
        info["gpu_driver"] = out.strip().splitlines()[0]
    except Exception:
        pass
    return info


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def timed(fn, device: str, repeats: int, warmup: int = 1):
    for _ in range(warmup):
        fn()
    _sync(device)
    values = []
    out = None
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        out = fn()
        _sync(device)
        values.append(time.perf_counter() - t0)
    return min(values), statistics.median(values), values, out


def cpu_torch_edges(result) -> dict:
    return {
        (frozenset((e.var_a, e.var_b)), tuple(sorted(e.conditioning))): e
        for tree in result.trees
        for e in tree
    }


def gpu_edge_keys(result, tree: int) -> set:
    return {
        (frozenset((e.var_a, e.var_b)), tuple(sorted(e.conditioning))) for e in result.trees[tree]
    }


def cpu_edge_keys(vine, tree: int) -> set:
    return {
        (frozenset(e["conditioned"]), tuple(sorted(e["conditioning"]))) for e in vine._edges[tree]
    }


def cpp_edge_copulas(vine) -> dict:
    return {
        (frozenset(e["conditioned"]), tuple(sorted(e["conditioning"]))): e["core"].pair_copula
        for tree in vine._edges
        for e in tree
    }


def selection_parity(u, result, cpp_vine, result_cpu=None) -> dict:
    d = u.shape[1]
    edge_sets_match = all(
        gpu_edge_keys(result, t) == cpu_edge_keys(cpp_vine, t) for t in range(d - 1)
    )
    independence_match = all(
        sum(e.independent for e in result.trees[t])
        == sum(e["core"].pair_copula.is_independence for e in cpp_vine._edges[t])
        for t in range(d - 1)
    )
    cpu_cops = cpp_edge_copulas(cpp_vine)
    dtheta = dA = dll = 0.0
    for tree in result.trees:
        for e in tree:
            if not e.fitted or e.independent:
                continue
            key = (frozenset((e.var_a, e.var_b)), tuple(sorted(e.conditioning)))
            pc = cpu_cops.get(key)
            if pc is None:
                continue
            dtheta = max(dtheta, float(np.max(np.abs(e.parameters - pc.parameters))))
            dA = max(dA, abs(float(e.log_normalizer) - pc.log_normalizer))
            dll = max(dll, abs(float(e.mean_loglik) - pc.mean_loglik))
    rows = min(256, u.shape[0])
    with np.errstate(all="ignore"):
        lpg = np.asarray(result.to_vinecop().logpdf(u[:rows]))
        lpc = np.asarray(cpp_vine.logpdf(u[:rows]))
    out = {
        "edge_sets_match": bool(edge_sets_match),
        "independence_match": bool(independence_match),
        "max_abs_dtheta": dtheta,
        "max_abs_dlog_normalizer": dA,
        "max_abs_dmean_loglik": dll,
        "max_abs_dlogpdf": float(np.max(np.abs(lpg - lpc))),
        "mean_abs_dlogpdf": float(np.mean(np.abs(lpg - lpc))),
    }
    if result_cpu is not None:
        edges_match_torch = all(
            gpu_edge_keys(result, t)
            == {
                (frozenset((e.var_a, e.var_b)), tuple(sorted(e.conditioning)))
                for e in result_cpu.trees[t]
            }
            for t in range(d - 1)
        )
        edges_cpu = cpu_torch_edges(result_cpu)
        torch_dtheta = 0.0
        for e in result.edges:
            if not e.fitted or e.independent:
                continue
            key = (frozenset((e.var_a, e.var_b)), tuple(sorted(e.conditioning)))
            other = edges_cpu.get(key)
            if other is not None:
                torch_dtheta = max(
                    torch_dtheta, float(np.max(np.abs(e.parameters - other.parameters)))
                )
        lpt = np.asarray(result_cpu.to_vinecop().logpdf(u[:rows]))
        out.update(
            {
                "edges_match_torch_cpu": bool(edges_match_torch),
                "max_abs_dtheta_torch_cpu": torch_dtheta,
                "max_abs_dlogpdf_torch_cpu": float(np.max(np.abs(lpg - lpt))),
            }
        )
    return out


def run_selection(args, info: dict, out) -> None:
    cases = QUICK_SELECTION if args.quick else SELECTION_CASES
    repeats = 1 if args.quick else args.repeats
    cuda = torch.cuda.is_available() and not args.cpu_only
    selector_kwargs = dict(
        stat_dtype=args.stat_dtype,
        chunk_pairs=args.chunk_pairs,
        compile=args.compile,
        selection_criterion="aic",
        max_trees=None,
    )
    for d, n in cases:
        u = ar1(n, d)
        print(f"[selection] d={d} n={n}", flush=True)
        controls = av.FitControlsVinecop(trunc_lvl=None, num_threads=args.threads)

        def fit_cpp(u=u, controls=controls):
            return av.Vinecop.from_data(u, controls=controls)

        cpp_min, cpp_med, cpp_times, cpp_vine = timed(fit_cpp, "cpu", repeats)
        row = {
            "suite": "selection",
            "machine": info,
            "d": d,
            "n": n,
            "seed": 0,
            "rho": RHO,
            "threads_cpp": args.threads,
            "torch_threads": args.torch_threads,
            "stat_dtype": args.stat_dtype,
            "chunk_pairs": args.chunk_pairs,
            "compile": args.compile,
            "cpp_median_s": cpp_med,
            "cpp_min_s": cpp_min,
            "cpp_times_s": cpp_times,
        }
        cuda_result = None
        if cuda:
            sel = GpuSelector(device="cuda", **selector_kwargs)

            def run_cuda(sel=sel, u=u):
                return sel.select(u)

            tmin, tmed, times, cuda_result = timed(run_cuda, "cuda", repeats)
            row.update(
                {
                    "cuda_median_s": tmed,
                    "cuda_min_s": tmin,
                    "cuda_times_s": times,
                    "cuda_fallback": bool(cuda_result.fallback),
                    "cuda_device": cuda_result.device,
                    "cuda_stages": {
                        k: float(v) for k, v in cuda_result.metrics.items() if k != "total"
                    },
                    "speedup_cuda_vs_cpp": cpp_med / max(tmed, 1e-12),
                }
            )
        cpu_torch_result = None
        if not args.skip_cpu_torch:
            sel_cpu = GpuSelector(device="cpu", **selector_kwargs)
            t0 = time.perf_counter()
            cpu_torch_result = sel_cpu.select(u)
            cpu_torch_s = time.perf_counter() - t0
            row.update(
                {
                    "torch_cpu_s": cpu_torch_s,
                    "torch_cpu_fallback": bool(cpu_torch_result.fallback),
                }
            )
            if cuda:
                row["speedup_cuda_vs_torch_cpu"] = cpu_torch_s / max(row["cuda_median_s"], 1e-12)
        if cuda:
            row["parity"] = selection_parity(u, cuda_result, cpp_vine, cpu_torch_result)
        if cpu_torch_result is not None:
            # Also report the CPU-torch selector parity against the C++ reference.
            row["torch_cpu_parity"] = selection_parity(u, cpu_torch_result, cpp_vine)
        out.write(json.dumps(row) + "\n")
        extra = ""
        if cuda:
            extra = f" | cuda {row['cuda_median_s']:.4f}s ({row['speedup_cuda_vs_cpp']:.2f}x)"
        if cpu_torch_result is not None:
            extra += f" | torch-cpu {row['torch_cpu_s']:.4f}s"
        print(f"  cpp {row['cpp_median_s']:.4f}s{extra}", flush=True)


# ------------------------------------------------------------------ differentiable torch


def _pair_outputs(device: str, n: int, theta, log_norm, u, v, q):
    d = torch.device(device)
    ut = torch.tensor(u[:n], dtype=torch.float64, device=d)
    vt = torch.tensor(v[:n], dtype=torch.float64, device=d)
    qt = torch.tensor(q[:n], dtype=torch.float64, device=d)
    from atomvine.torch import hfunc1, hinv1, logpdf

    def forward():
        return logpdf(ut, vt, theta, log_norm)

    def backward():
        ut2 = ut.clone().requires_grad_(True)
        th2 = theta.clone().requires_grad_(True)
        value = logpdf(ut2, vt, th2, log_norm).sum()
        value.backward()
        return value.detach(), ut2.grad.detach(), th2.grad.detach()

    return {
        "pair_logpdf": forward,
        "pair_logpdf_backward": backward,
        "pair_hfunc1": lambda: hfunc1(ut, vt, theta, log_norm),
        "pair_hinv1": lambda: hinv1(ut, qt, theta, log_norm),
    }


def _vine_outputs(device: str, n: int, tv, u_all):
    d = torch.device(device)
    rows = torch.tensor(u_all[:n], dtype=torch.float64, device=d)

    def logpdf():
        with torch.no_grad():
            return tv.logpdf(rows, checkpoint=False)

    def backward():
        rows2 = rows.clone().requires_grad_(True)
        tv.parameters.grad = None
        # Keep the parameter tensor connected without mutating the shared module.
        old = tv.parameters
        tv.parameters = old.detach().clone().requires_grad_(True)
        value = tv.loglik(rows2, checkpoint=False, n_nodes=8)
        value.backward()
        out = (value.detach(), rows2.grad.detach(), tv.parameters.grad.detach())
        tv.parameters = old
        return out

    return {
        "vine_logpdf": logpdf,
        "vine_loglik_backward": backward,
        "vine_rosenblatt": lambda: tv.rosenblatt(rows),
        "vine_inverse_rosenblatt": lambda: tv.inverse_rosenblatt(rows),
    }


def run_torch(args, info: dict, out) -> None:
    cuda = torch.cuda.is_available() and not args.cpu_only
    devices = (["cpu"] + (["cuda"] if cuda else [])) if not args.cpu_only else ["cpu"]
    d = 5
    max_n = 100_000
    u_all = ar1(max_n, d, seed=7)
    fit_u = u_all[:TRAIN_ROWS]
    pair = av.Bicop.from_data(fit_u[:, :2])
    vine = av.Vinecop.from_data(
        fit_u,
        controls=av.FitControlsVinecop(trunc_lvl=None, num_threads=args.threads),
    )
    from atomvine.torch import Vinecop

    q_all = np.random.default_rng(11).uniform(1e-6, 1.0 - 1e-6, max_n)

    op_sizes = {
        "pair_logpdf": {"cpu": [1_000, 10_000, 100_000], "cuda": [1_000, 10_000, 100_000]},
        "pair_logpdf_backward": {"cpu": [1_000, 10_000], "cuda": [1_000, 10_000, 100_000]},
        "pair_hfunc1": {"cpu": [1_000, 10_000], "cuda": [1_000, 10_000, 100_000]},
        "pair_hinv1": {"cpu": [1_000], "cuda": [1_000, 10_000, 100_000]},
        "vine_logpdf": {"cpu": [100, 1_000], "cuda": [100, 1_000, 10_000]},
        "vine_loglik_backward": {"cpu": [100], "cuda": [100, 1_000]},
        "vine_rosenblatt": {"cpu": [100], "cuda": [100, 1_000]},
        "vine_inverse_rosenblatt": {"cpu": [100], "cuda": [100, 1_000]},
    }
    if args.quick:
        op_sizes = {
            "pair_logpdf": {"cpu": [1_000], "cuda": [1_000]},
            "pair_logpdf_backward": {"cpu": [1_000], "cuda": [1_000]},
            "pair_hfunc1": {"cpu": [1_000], "cuda": [1_000]},
            "pair_hinv1": {"cpu": [1_000], "cuda": [1_000]},
            "vine_logpdf": {"cpu": [100], "cuda": [100]},
            "vine_loglik_backward": {"cpu": [100], "cuda": [100]},
            "vine_rosenblatt": {"cpu": [100], "cuda": [100]},
            "vine_inverse_rosenblatt": {"cpu": [100], "cuda": [100]},
        }

    caches = {}
    for device in devices:
        torch_device = torch.device(device)
        theta = torch.tensor(pair.parameters, dtype=torch.float64, device=torch_device)
        log_norm = torch.tensor(pair.log_normalizer, dtype=torch.float64, device=torch_device)
        tv = Vinecop.from_vinecop(
            vine, device=device, recompute_normalizer=False, dtype=torch.float64
        )
        for op, sizes_by_device in op_sizes.items():
            for n in sizes_by_device[device]:
                print(f"[torch] {device} {op} n={n}", flush=True)
                if op.startswith("pair_"):
                    funcs = _pair_outputs(
                        device,
                        n,
                        theta,
                        log_norm,
                        u_all[:, 0],
                        u_all[:, 1],
                        q_all,
                    )
                else:
                    funcs = _vine_outputs(device, n, tv, u_all)
                fn = funcs[op]
                repeats = 1 if (args.quick or device == "cpu") else 2
                if op in {"pair_hfunc1", "pair_hinv1"}:
                    repeats = 1
                if device == "cpu" and op in {"pair_hinv1", "vine_logpdf", "vine_loglik_backward"}:
                    repeats = 1
                tmin, tmed, times, value = timed(
                    fn, device, repeats, warmup=1 if repeats > 1 else 0
                )
                if isinstance(value, torch.Tensor):
                    value_cpu = value.detach().cpu()
                elif isinstance(value, tuple):
                    value_cpu = tuple(x.detach().cpu() for x in value)
                else:
                    value_cpu = value
                parity_max = None
                if device == "cuda":
                    ref = caches.get((op, n))
                    if ref is not None:
                        if isinstance(value_cpu, tuple):
                            parity_max = max(
                                float((a - b).abs().max())
                                for a, b in zip(value_cpu, ref, strict=True)
                            )
                        else:
                            parity_max = float((value_cpu - ref).abs().max())
                else:
                    caches[(op, n)] = value_cpu
                row = {
                    "suite": "torch",
                    "machine": info,
                    "op": op,
                    "d": d,
                    "n": n,
                    "device": device,
                    "torch_threads": args.torch_threads,
                    "threads_cpp": args.threads,
                    "median_s": tmed,
                    "min_s": tmin,
                    "times_s": times,
                    "parity_max_abs_diff_vs_cpu": parity_max,
                }
                out.write(json.dumps(row) + "\n")
                print(f"  median {tmed:.4f}s", flush=True)


def print_report(paths: list[str]) -> None:
    rows = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    sel = [r for r in rows if r.get("suite") == "selection"]
    if sel:
        print("### R-vine selection (seconds, median)\n")
        header = (
            "| d | n | CUDA | C++ CPU | speedup | torch CPU | fallback | edges "
            "| max \\|dtheta\\| | max \\|dlogpdf\\| |"
        )
        print(header)
        print("|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|")
        for r in sel:
            cuda = f"{r['cuda_median_s']:.4f}" if "cuda_median_s" in r else "-"
            sp = f"{r['speedup_cuda_vs_cpp']:.2f}x" if "speedup_cuda_vs_cpp" in r else "-"
            tcpu = f"{r['torch_cpu_s']:.4f}" if "torch_cpu_s" in r else "-"
            fb = str(r.get("cuda_fallback", "-"))
            par = r.get("parity", {})
            edges = str(par.get("edge_sets_match", "-"))
            dtheta = f"{par['max_abs_dtheta']:.2e}" if "max_abs_dtheta" in par else "-"
            dlp = f"{par['max_abs_dlogpdf']:.2e}" if "max_abs_dlogpdf" in par else "-"
            print(
                f"| {r['d']} | {r['n']} | {cuda} | {r['cpp_median_s']:.4f} | {sp} "
                f"| {tcpu} | {fb} | {edges} | {dtheta} | {dlp} |"
            )
    torch_rows = [r for r in rows if r.get("suite") == "torch"]
    if torch_rows:
        print("\n### Differentiable torch operations (seconds, median)\n")
        print("| op | n | CPU | CUDA | speedup | max diff CUDA vs CPU |")
        print("|---|---:|---:|---:|---:|---:|")
        times = {(r["op"], r["n"], r["device"]): r for r in torch_rows}
        keys = sorted({(r["op"], r["n"]) for r in torch_rows})
        for op, n in keys:
            cpu = times.get((op, n, "cpu"))
            cuda = times.get((op, n, "cuda"))
            c = f"{cpu['median_s']:.4f}" if cpu else "-"
            g = f"{cuda['median_s']:.4f}" if cuda else "-"
            sp = f"{cpu['median_s'] / cuda['median_s']:.1f}x" if cpu and cuda else "-"
            diff = cuda.get("parity_max_abs_diff_vs_cpu") if cuda else None
            df = f"{diff:.2e}" if diff is not None else "-"
            print(f"| {op} | {n} | {c} | {g} | {sp} | {df} |")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="benchmarks/results/gpu_backend.jsonl")
    ap.add_argument("--suite", choices=("selection", "torch", "all"), default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for C++ reference / fits")
    ap.add_argument("--torch-threads", type=int, default=4, help="torch intra-op CPU threads")
    ap.add_argument("--stat-dtype", choices=("float32", "float64"), default="float32")
    ap.add_argument("--chunk-pairs", type=int, default=128)
    ap.add_argument("--compile", action="store_true", help="enable torch.compile for atom stats")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--skip-cpu-torch", action="store_true")
    ap.add_argument("--report", nargs="+", metavar="JSONL")
    args = ap.parse_args(argv)
    if args.report:
        print_report(args.report)
        return 0
    torch.set_num_threads(args.torch_threads)
    info = machine()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(info), flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with path.open("a") as f:
            if args.suite in ("selection", "all"):
                run_selection(args, info, f)
            if args.suite in ("torch", "all"):
                run_torch(args, info, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
