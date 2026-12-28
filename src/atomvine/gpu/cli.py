"""Command line entry point for :mod:`atomvine.gpu`."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import atomvine as av
from atomvine.gpu import GpuSelector, SelectionResult
from atomvine.gpu._model import norm_cdf


def _synthetic(n: int, d: int, rho: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, d))
    x = np.empty_like(z)
    x[:, 0] = z[:, 0]
    for j in range(1, d):
        x[:, j] = rho * x[:, j - 1] + np.sqrt(1.0 - rho**2) * z[:, j]
    return norm_cdf(x)


def _load(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        return np.load(path)
    return np.loadtxt(path, delimiter=",")


def _edge_keys(result: SelectionResult, tree: int) -> set[tuple[frozenset[int], tuple[int, ...]]]:
    return {(frozenset((e.var_a, e.var_b)), e.conditioning) for e in result.trees[tree]}


def _cpu_edge_keys(vine, tree: int) -> set[tuple[frozenset[int], tuple[int, ...]]]:
    edges = vine._edges[tree]
    return {(frozenset(e["conditioned"]), tuple(sorted(e["conditioning"]))) for e in edges}


def _result_dict(result: SelectionResult) -> dict:
    return {
        "dim": result.dim,
        "n_obs": result.n_obs,
        "device": result.device,
        "selection_criterion": result.selection_criterion,
        "fallback": result.fallback,
        "metrics": dict(result.metrics),
        "trees": [
            [
                {
                    "a": e.a,
                    "b": e.b,
                    "s": e.s,
                    "var_a": e.var_a,
                    "var_b": e.var_b,
                    "conditioning": list(e.conditioning),
                    "mean_loglik": e.mean_loglik,
                    "edf": e.edf,
                    "iterations": e.iterations,
                    "failed": e.failed,
                    "fitted": e.fitted,
                    "independent": e.independent,
                }
                for e in tree
            ]
            for tree in result.trees
        ],
    }


def _compare_with_cpu(
    u: np.ndarray, result: SelectionResult, num_threads: int, file=sys.stdout
) -> None:
    fitted_trees = int(result.metrics["fitted_trees"])
    ctl = av.FitControlsVinecop(
        trunc_lvl=fitted_trees,
        num_threads=num_threads,
        selection_criterion=result.selection_criterion,
    )
    with np.errstate(all="ignore"):
        cpu = av.Vinecop.from_data(u, controls=ctl)
    print("\nCPU comparison (atomvine C++)", file=file)
    print(f"  fitted in {cpu.fit_stats['candidate_fits']} candidate fits", file=file)
    for tree in range(fitted_trees):
        gpu_keys = _edge_keys(result, tree)
        cpu_keys = _cpu_edge_keys(cpu, tree)
        print(
            f"  tree {tree}: gpu {len(gpu_keys)} edges, cpu {len(cpu_keys)} edges, "
            f"identical set: {gpu_keys == cpu_keys}",
            file=file,
        )
    gpu_vine = result.to_vinecop()
    m = min(256, u.shape[0])
    a = np.asarray(gpu_vine.logpdf(u[:m]))
    b = np.asarray(cpu.logpdf(u[:m]))
    print(
        f"  logpdf on first {m} rows: max |gpu - cpu| = {np.max(np.abs(a - b)):.3e}",
        file=file,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="atomvine-gpu",
        description="Select an ATOMS8 vine structure on the GPU (all trees by default).",
    )
    ap.add_argument("--data", help="CSV or .npy file of pseudo-observations in [0, 1]")
    ap.add_argument("--d", type=int, default=10, help="dimension of the synthetic data")
    ap.add_argument("--n", type=int, default=10_000, help="number of synthetic observations")
    ap.add_argument("--rho", type=float, default=0.5, help="AR(1) coefficient")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", help="torch device, e.g. cuda, cuda:1 or cpu")
    ap.add_argument(
        "--max-trees",
        type=int,
        default=None,
        help="trees to fit (default: all d-1; lower values complete with independence)",
    )
    ap.add_argument(
        "--selection-criterion",
        choices=("aic", "bic", "loglik"),
        default="aic",
        help="per-edge independence criterion, applied during selection",
    )
    ap.add_argument(
        "--fallback",
        choices=("cpu", "raise"),
        default="cpu",
        help="fall back to the C++ selector if the GPU structure is not a valid R-vine",
    )
    ap.add_argument("--stat-dtype", choices=("float32", "float64"), default="float32")
    ap.add_argument("--chunk-pairs", type=int, default=128)
    ap.add_argument(
        "--compile",
        dest="compile",
        action="store_true",
        default=False,
        help="opt in to torch.compile (slower for a single run; see docs)",
    )
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--compare-cpu", action="store_true", help="compare with Vinecop.from_data")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for --compare-cpu")
    ap.add_argument("--json", action="store_true", help="print a JSON result instead of prose")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.data:
        u = _load(args.data)
    else:
        u = _synthetic(args.n, args.d, args.rho, args.seed)

    selector = GpuSelector(
        device=args.device,
        stat_dtype=args.stat_dtype,
        chunk_pairs=args.chunk_pairs,
        compile=args.compile,
        max_trees=args.max_trees,
        selection_criterion=args.selection_criterion,
        fallback=args.fallback,
    )
    result = selector.select(u)
    if args.json:
        print(json.dumps(_result_dict(result), indent=2))
    else:
        print(result.summary())
        for name, value in result.metrics.items():
            if name == "total":
                continue
            if name.endswith("fits") or "iterations" in name or "failures" in name:
                print(f"  {name}: {int(value)}")
            elif name == "fitted_trees":
                continue
            else:
                print(f"  {name}: {value * 1e3:.1f} ms")

    if args.compare_cpu:
        _compare_with_cpu(u, result, args.threads, file=sys.stderr if args.json else sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
