"""Benchmark suite v2 (issue #16): fair comparisons for atomvine and pyvinecopulib.

The suite complements run.py and odd_shapes.py with the pieces reviewers asked for:

  shapes    Pair-copula accuracy (KL to the truth) on the six Gaussian-mixture shapes and
            the Mixture I--III shapes of arXiv:1603.04229, for ATOMS8, TLL constant/quadratic
            and grid-size variants, and parametric one-/two-parameter families fitted by itau.
  pair-eval Pair-level evaluation timings: pdf, cdf, hfunc1, hfunc2, hinv1, hinv2.
  vine-fixed Vine fits on the same fixed structure, a random R-vine structure, and Dissmann
            structure selection (each library's tree criterion is recorded), for Gaussian
            AR(1), a Gaussian mixture and a random parametric R-vine.
  vine-eval Vine-level evaluation timings: pdf, rosenblatt, inverse_rosenblatt, simulate.

All methods see the same pseudo-observations and use the same pair-family selection criterion
(--criterion, default AIC) and independence rule.  Fixed-structure comparisons avoid the tree
criterion entirely; selected-structure rows record the tree criterion used (atomvine uses its
Dissmann log-likelihood MST, pyvinecopulib uses --pv-tree-criterion, default tau).

One JSON object is written per row to --out and completed rows are skipped, so an interrupted
run resumes.  Independent fit jobs run in --threads worker processes (one thread per fit) for
shapes and vine-fixed; evaluation timings are measured sequentially with --eval-threads
(default 1) so the two libraries are compared under the same thread count.

Examples:
  python benchmarks/suite_v2.py --suite all --out benchmarks/results/suite_v2.jsonl \
      --threads 16 --report-out benchmarks/results/suite_v2_report.txt
  python benchmarks/suite_v2.py --suite all --quick --out benchmarks/out/v2_quick.jsonl
  python benchmarks/suite_v2.py --report benchmarks/results/suite_v2.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

import atomvine as av  # noqa: E402

warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", DeprecationWarning)

sys_path = Path(__file__).resolve().parent
import sys  # noqa: E402

if str(sys_path) not in sys.path:
    sys.path.insert(0, str(sys_path))

import odd_shapes  # noqa: E402
from dgp import REGISTRY, DGP  # noqa: E402

try:
    import pyvinecopulib as pv
except ImportError:  # pragma: no cover - the atomvine-only parts still work
    pv = None

try:
    import scipy  # noqa: E402
except ImportError:  # pragma: no cover
    scipy = None


# ----------------------------------------------------------------------------- methods

#: Default methods for the pair-level suites (shapes, pair-eval), including both grid sizes.
DEFAULT_METHODS = [
    "atoms8",
    "tll-constant",
    "tll-quadratic",
    "tll-quadratic-g15",
    "tll-quadratic-g60",
    "par-itau",
]
#: Default methods for the vine suites: grid-60 TLL is very expensive inside a vine, and the
#: pair-level suites already report the grid-size trade-off.  Pass --methods to include it.
DEFAULT_VINE_METHODS = [
    "atoms8",
    "tll-constant",
    "tll-quadratic",
    "tll-quadratic-g15",
    "par-itau",
]
QUICK_METHODS = [
    "atoms8",
    "tll-constant",
    "tll-quadratic",
    "tll-quadratic-g15",
    "par-itau",
]
PAIR_ALIASES = {"atoms8": "atomvine", "atoms8-mle": "atomvine-mle"}
PAIR_METHOD_ORDER = [
    "atoms8",
    "atoms8-mle",
    "tll-constant",
    "tll-linear",
    "tll-constant-g15",
    "tll-quadratic",
    "tll-quadratic-g15",
    "tll-constant-g60",
    "tll-quadratic-g60",
    "par-itau",
    "sink4",
    "sink4-auto",
]
VINE_METHOD_ORDER = PAIR_METHOD_ORDER + ["mixed"]
VINE_METHODS = (
    {"atoms8", "atoms8-mle", "par-itau", "sink4", "mixed"}
    | set(odd_shapes.TLL_VARIANTS)
)

PAIR_EVAL_OPS = ["pdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2"]
VINE_EVAL_OPS = ["pdf", "rosenblatt", "inverse_rosenblatt", "simulate"]


def pair_method_name(method: str) -> str:
    """Map a suite method name to the name used by odd_shapes.fit."""
    name = PAIR_ALIASES.get(method, method)
    if name not in odd_shapes.ALL_METHODS:
        raise ValueError(f"unknown pair method {method!r}")
    return name


def validate_methods(methods: list[str], suite: str) -> list[str]:
    methods = [m.strip() for m in methods if m.strip()]
    if not methods:
        raise ValueError("no methods given")
    for m in methods:
        if suite in ("shapes", "pair-eval"):
            pair_method_name(m)
        elif m not in VINE_METHODS:
            raise ValueError(f"unknown vine method {m!r}; choose from {sorted(VINE_METHODS)}")
    return methods


# ----------------------------------------------------------------------------- io / machine


def machine() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "host": platform.node(),
        "cpu": cpu,
        "cores": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": getattr(scipy, "__version__", None),
        "atomvine": av.__version__,
        "pyvinecopulib": getattr(pv, "__version__", None),
        "kernels": av.kernel_name(),
    }


class Log:
    """Append-only JSONL log that skips keys already written."""

    def __init__(self, path: Path, overwrite: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and self.path.exists():
            self.path.unlink()
        self.done: set[str] = set()
        self.has_meta = False
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("meta"):
                    self.has_meta = True
                elif "key" in rec:
                    self.done.add(rec["key"])

    def write_meta(self, meta: dict) -> None:
        if self.has_meta:
            return
        self._append({"meta": True, **meta})
        self.has_meta = True

    def _append(self, row: dict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def write(self, row: dict, echo: bool = True) -> None:
        self._append(row)
        if "key" in row:
            self.done.add(row["key"])
        if echo:
            short = {k: v for k, v in row.items() if k not in ("machine", "matrix")}
            print(json.dumps(short), flush=True)


# ----------------------------------------------------------------------------- timing


def timed(fn, reps: int = 3) -> dict:
    """Run fn once as warm-up then reps times; return summary in seconds."""
    fn()
    vals = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        vals.append(time.perf_counter() - t0)
    arr = np.asarray(vals, dtype=float)
    return {
        "median_s": float(np.median(arr)),
        "min_s": float(np.min(arr)),
        "mean_s": float(np.mean(arr)),
        "std_s": float(np.std(arr)),
    }


def _is_atomvine_model(model) -> bool:
    return isinstance(model, av.Bicop) or type(model).__name__ == "Sink4Bicop"


def _family_counts_vine(model) -> dict[str, int]:
    if isinstance(model, av.Vinecop):
        flat = [f for tree in model.families for f in tree]
    else:
        d = model.dim
        flat = [
            str(model.get_family(t, e)).split(".")[-1]
            for t in range(d - 1)
            for e in range(d - 1 - t)
        ]
    out: dict[str, int] = {}
    for f in flat:
        out[f] = out.get(f, 0) + 1
    return dict(sorted(out.items()))


# ----------------------------------------------------------------------------- pair shapes


def _shape_job(args):
    shape_name, seed, ns, n_test, methods, done = args
    shape = {s.name: s for s in odd_shapes.SHAPES}[shape_name]
    ut, lt = shape.sample(n_test, 10_000 + seed)
    recs = []
    for n in ns:
        u, _ = shape.sample(n, seed + 1)
        up = av.to_pseudo_obs(u)
        for method in methods:
            if method == "atoms8-mle" and n < 10_000:
                continue
            key = f"shapes|{shape.name}|{n}|{seed}|{method}"
            if key in done:
                continue
            rec = {}
            try:
                t0 = time.perf_counter()
                m = odd_shapes.fit(pair_method_name(method), up)
                secs = time.perf_counter() - t0
                lf = odd_shapes.logdens(m, ut)
                ok = np.isfinite(lf)
                rec = {
                    "kl": float(np.mean(lt[ok] - lf[ok])),
                    "nonfinite": int((~ok).sum()),
                    "fit_s": secs,
                    "chosen": odd_shapes._chosen(m),
                }
            except Exception as e:  # record and keep going
                rec = {"error": f"{type(e).__name__}: {e}"}
            rec.update(
                key=key,
                suite="shapes",
                shape=shape.name,
                source=shape.source,
                n=n,
                seed=seed,
                method=method,
                n_test=n_test,
            )
            recs.append(rec)
    return recs


def run_shapes(log: Log, args, methods: list[str], quick: bool) -> None:
    if pv is None:
        raise RuntimeError("pyvinecopulib is required for the benchmark suites")
    if quick:
        default_ns, default_seeds, default_n_test = [500, 2_000], 2, 20_000
    else:
        default_ns, default_seeds, default_n_test = (
            [500, 2_000, 10_000, 100_000],
            5,
            100_000,
        )
    ns = (
        [int(x) for x in args.shape_n.split(",")]
        if args.shape_n
        else default_ns
    )
    n_seeds = args.shape_seeds or default_seeds
    seeds = range(n_seeds)
    n_test = args.shape_n_test or default_n_test
    shapes = odd_shapes.SHAPE_SETS[args.shape_set]
    done_list = list(log.done)
    jobs = [
        (shape.name, seed, ns, n_test, methods, set(done_list))
        for shape in shapes
        for seed in seeds
    ]
    workers = max(1, min(args.threads, len(jobs)))
    print(
        f"== suite shapes ({len(shapes)} shapes, n={ns}, seeds={len(list(seeds))}, "
        f"methods={methods}, workers={workers})",
        flush=True,
    )
    if workers == 1:
        for job in jobs:
            for rec in _shape_job(job):
                log.write(rec)
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for recs in ex.map(_shape_job, jobs):
            for rec in recs:
                log.write(rec)


# ----------------------------------------------------------------------------- pair eval


def _pair_eval_call(model, op: str, is_av: bool, u_c, u_f, eval_threads: int):
    if is_av:
        return getattr(model, op)(u_c)
    return getattr(model, op)(u_f, num_threads=eval_threads)


def run_pair_eval(log: Log, args, methods: list[str], quick: bool) -> None:
    if pv is None:
        raise RuntimeError("pyvinecopulib is required for the benchmark suites")
    from run import PAIR_CASES

    pair_n = args.pair_n or (2_000 if quick else 10_000)
    eval_n = args.eval_n or (10_000 if quick else 100_000)
    reps = args.eval_reps or (2 if quick else 5)
    seed = args.pair_seed
    rng = np.random.default_rng(20_000 + seed)
    u_eval = np.clip(rng.random((eval_n, 2)), 1e-12, 1 - 1e-12)
    u_c = np.ascontiguousarray(u_eval)
    u_f = np.asfortranarray(u_eval)
    print(
        f"== suite pair-eval (cases={len(PAIR_CASES)}, n={pair_n}, eval_n={eval_n}, "
        f"reps={reps}, eval_threads={args.eval_threads})",
        flush=True,
    )
    for case_name, make in PAIR_CASES:
        truth = make()
        u = truth.sample(pair_n, seeds=[seed + 1])
        up = av.to_pseudo_obs(u)
        for method in methods:
            op_keys = {
                op: (
                    f"pair-eval|{case_name}|{method}|{op}|{pair_n}|{seed}|"
                    f"{eval_n}|{args.eval_threads}|{reps}"
                )
                for op in PAIR_EVAL_OPS
            }
            if all(k in log.done for k in op_keys.values()):
                continue
            try:
                t0 = time.perf_counter()
                model = odd_shapes.fit(pair_method_name(method), up)
                fit_s = time.perf_counter() - t0
                is_av = _is_atomvine_model(model)
                chosen = odd_shapes._chosen(model)
                for op in PAIR_EVAL_OPS:
                    key = op_keys[op]
                    if key in log.done:
                        continue
                    timing = timed(
                        lambda op=op: _pair_eval_call(
                            model, op, is_av, u_c, u_f, args.eval_threads
                        ),
                        reps,
                    )
                    row = {
                        "key": key,
                        "suite": "pair-eval",
                        "case": case_name,
                        "method": method,
                        "operation": op,
                        "n": pair_n,
                        "seed": seed,
                        "eval_n": eval_n,
                        "eval_threads": args.eval_threads,
                        "reps": reps,
                        "fit_s": fit_s,
                        "chosen": chosen,
                        **timing,
                    }
                    log.write(row)
            except Exception as e:
                for op in PAIR_EVAL_OPS:
                    key = op_keys[op]
                    if key not in log.done:
                        log.write(
                            {
                                "key": key,
                                "suite": "pair-eval",
                                "case": case_name,
                                "method": method,
                                "operation": op,
                                "n": pair_n,
                                "seed": seed,
                                "eval_n": eval_n,
                                "eval_threads": args.eval_threads,
                                "reps": reps,
                                "error": f"{type(e).__name__}: {e}",
                            }
                        )


# ----------------------------------------------------------------------------- vine fitting


def _vine_controls(method: str, criterion: str, pv_tree_criterion: str):
    """Build library controls (num_threads=1) for one vine method."""
    if method in ("atoms8", "atoms8-mle", "sink4", "mixed"):
        fams = {
            "atoms8": ("atoms8",),
            "atoms8-mle": ("atoms8",),
            "sink4": ("sink4",),
            "mixed": ("atoms8", "sink4"),
        }[method]
        ctl = av.FitControlsVinecop(
            family_set=fams,
            selection_criterion=criterion,
            num_threads=1,
        )
        if method == "atoms8-mle":
            ctl.penalty = 0.0
        return "av", ctl
    if method in odd_shapes.TLL_VARIANTS:
        if pv is None:
            raise RuntimeError("pyvinecopulib not installed")
        nm, grid = odd_shapes.TLL_VARIANTS[method]
        ctl = pv.FitControlsVinecop(
            family_set=[pv.BicopFamily.tll, pv.BicopFamily.indep],
            nonparametric_method=nm,
            nonparametric_grid_size=grid,
            selection_criterion=criterion,
            tree_criterion=pv_tree_criterion,
            num_threads=1,
        )
        return "pv", ctl
    if method == "par-itau":
        if pv is None:
            raise RuntimeError("pyvinecopulib not installed")
        ctl = pv.FitControlsVinecop(
            family_set=odd_shapes.parametric_itau_families(),
            parametric_method="itau",
            selection_criterion=criterion,
            tree_criterion=pv_tree_criterion,
            num_threads=1,
        )
        return "pv", ctl
    raise ValueError(method)


def fit_vine(method: str, u: np.ndarray, matrix, criterion: str, pv_tree_criterion: str):
    """Fit one vine (num_threads=1) and return (model, fit_seconds, kind)."""
    kind, ctl = _vine_controls(method, criterion, pv_tree_criterion)
    if kind == "av":
        u_in = np.ascontiguousarray(u)
        M = None if matrix is None else np.asarray(matrix, dtype=np.int64)
        t0 = time.perf_counter()
        model = av.Vinecop.from_data(u_in, ctl, matrix=M)
        return model, time.perf_counter() - t0, kind
    u_in = np.asfortranarray(u)
    M = None if matrix is None else np.asfortranarray(np.asarray(matrix, dtype=np.uint64))
    t0 = time.perf_counter()
    model = pv.Vinecop.from_data(u_in, ctl, matrix=M)
    return model, time.perf_counter() - t0, kind


def vine_logdens(model, kind: str, u: np.ndarray, threads: int = 1) -> np.ndarray:
    if kind == "av":
        lf = model.logpdf(np.ascontiguousarray(u), num_threads=threads)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            lf = np.log(
                np.maximum(model.pdf(np.asfortranarray(u), num_threads=threads), 1e-300)
            )
    return np.asarray(lf)


def _matrix_list(M) -> list[list[int]]:
    return np.asarray(M).astype(np.int64).tolist()


def _vine_structure(dgp: DGP, d: int, seed: int, structure: str):
    if structure == "fixed":
        if dgp.matrix is None:
            raise ValueError(f"DGP {dgp.name} has no matrix")
        return np.asarray(dgp.matrix, dtype=np.int64), None
    if structure == "random":
        if pv is None:
            raise RuntimeError("pyvinecopulib not installed")
        structure_seed = 20_000 + 100 * d + seed
        s = pv.RVineStructure.sample(
            d, natural_order=False, seeds=[int(structure_seed)]
        )
        return np.asarray(s.matrix, dtype=np.int64), structure_seed
    if structure == "dissmann":
        return None, None
    raise ValueError(f"unknown structure {structure!r}")


def _tree_criterion_label(structure: str, method: str, pv_tree_criterion: str) -> str:
    if structure in ("fixed", "random"):
        return "none (fixed matrix)"
    if method in ("atoms8", "atoms8-mle", "sink4", "mixed"):
        return "loglik-mst"
    return pv_tree_criterion


def _vine_fixed_job(args):
    dgp_name, d, n, seed, structures, methods, criterion, pv_tree_criterion, n_test, done = args
    if dgp_name == "param-vine":
        dgp = REGISTRY[dgp_name](d, seed)
    else:
        dgp = REGISTRY[dgp_name](d)
    u_train = dgp.sample(n, 2 * seed)
    up = av.to_pseudo_obs(u_train)
    ut = dgp.sample(n_test, 2 * seed + 1)
    lt = np.asarray(dgp.logpdf(ut), dtype=float)
    truth_ll = float(np.mean(lt))
    recs = []
    for structure in structures:
        M, structure_seed = _vine_structure(dgp, d, seed, structure)
        for method in methods:
            key = (
                f"vine-fixed|{dgp_name}|{d}|{n}|{seed}|{structure}|{method}|"
                f"{criterion}|{pv_tree_criterion}"
            )
            if key in done:
                continue
            rec = {}
            try:
                model, fit_s, kind = fit_vine(method, up, M, criterion, pv_tree_criterion)
                lf = vine_logdens(model, kind, ut, threads=1)
                ok = np.isfinite(lf)
                rec = {
                    "kl": float(np.mean(lt[ok] - lf[ok])) if np.any(ok) else None,
                    "test_ll": float(np.mean(lf[ok])) if np.any(ok) else None,
                    "nonfinite": int((~ok).sum()),
                    "fit_s": fit_s,
                    "npars": float(model.npars),
                    "families": _family_counts_vine(model),
                    "matrix": _matrix_list(model.matrix),
                    "tree_criterion": _tree_criterion_label(
                        structure, method, pv_tree_criterion
                    ),
                }
            except Exception as e:  # record and keep going
                rec = {"error": f"{type(e).__name__}: {e}"}
            rec.update(
                key=key,
                suite="vine-fixed",
                dgp=dgp_name,
                d=d,
                n=n,
                seed=seed,
                data_seed=2 * seed,
                structure=structure,
                structure_seed=structure_seed,
                method=method,
                selection_criterion=criterion,
                pv_tree_criterion=pv_tree_criterion,
                n_test=n_test,
                truth_ll=truth_ll,
                fit_threads=1,
            )
            recs.append(rec)
    return recs


def run_vine_fixed(log: Log, args, methods: list[str], quick: bool) -> None:
    if pv is None:
        raise RuntimeError("pyvinecopulib is required for the benchmark suites")
    dgps = args.dgps.split(",")
    ds = [int(x) for x in args.d.split(",")]
    ns = (
        [int(x) for x in args.n.split(",")]
        if args.n
        else ([1_000, 2_000] if quick else [2_000, 10_000])
    )
    if quick:
        ds = [int(x) for x in args.d.split(",")] if args.d_explicit else [5]
    seeds = range(args.reps or (2 if quick else 3))
    structures = args.structures.split(",")
    n_test = args.n_test or (10_000 if quick else 20_000)
    for name in dgps:
        if name not in REGISTRY:
            raise ValueError(f"unknown DGP {name!r}")
    done_list = list(log.done)
    jobs = [
        (
            dgp_name,
            d,
            n,
            seed,
            structures,
            methods,
            args.criterion,
            args.pv_tree_criterion,
            n_test,
            set(done_list),
        )
        for dgp_name in dgps
        for d in ds
        for n in ns
        for seed in seeds
    ]
    workers = max(1, min(args.threads, len(jobs)))
    print(
        f"== suite vine-fixed (dgps={dgps}, d={ds}, n={ns}, seeds={len(list(seeds))}, "
        f"structures={structures}, methods={methods}, criterion={args.criterion}, "
        f"pv_tree_criterion={args.pv_tree_criterion}, workers={workers})",
        flush=True,
    )
    if workers == 1:
        for job in jobs:
            for rec in _vine_fixed_job(job):
                log.write(rec)
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for recs in ex.map(_vine_fixed_job, jobs):
            for rec in recs:
                log.write(rec)


# ----------------------------------------------------------------------------- vine eval


def _vine_eval_call(model, kind: str, op: str, u_c, u_f, w_c, w_f, n_eval, seed, threads):
    if kind == "av":
        if op == "pdf":
            return model.pdf(u_c, num_threads=threads)
        if op == "rosenblatt":
            return model.rosenblatt(u_c)
        if op == "inverse_rosenblatt":
            return model.inverse_rosenblatt(w_c)
        if op == "simulate":
            return model.simulate(n_eval, seeds=[seed])
        raise ValueError(op)
    if op == "pdf":
        return model.pdf(u_f, num_threads=threads)
    if op == "rosenblatt":
        return model.rosenblatt(u_f, num_threads=threads)
    if op == "inverse_rosenblatt":
        return model.inverse_rosenblatt(w_f, num_threads=threads)
    if op == "simulate":
        return model.simulate(n_eval, seeds=[seed], num_threads=threads)
    raise ValueError(op)


def run_vine_eval(log: Log, args, methods: list[str], quick: bool) -> None:
    if pv is None:
        raise RuntimeError("pyvinecopulib is required for the benchmark suites")
    dgps = args.vine_eval_dgps.split(",")
    d = args.eval_d or (5 if quick else 8)
    train_n = args.eval_train_n or (2_000 if quick else 10_000)
    eval_n = args.eval_n or (2_000 if quick else 10_000)
    reps = args.eval_reps or (2 if quick else 5)
    seed = args.eval_seed
    for name in dgps:
        if name not in REGISTRY:
            raise ValueError(f"unknown DGP {name!r}")
    print(
        f"== suite vine-eval (dgps={dgps}, d={d}, train_n={train_n}, eval_n={eval_n}, "
        f"reps={reps}, eval_threads={args.eval_threads})",
        flush=True,
    )
    rng = np.random.default_rng(30_000 + seed)
    for dgp_name in dgps:
        dgp = REGISTRY[dgp_name](d, seed) if dgp_name == "param-vine" else REGISTRY[dgp_name](d)
        M = None if dgp.matrix is None else np.asarray(dgp.matrix, dtype=np.int64)
        u_train = dgp.sample(train_n, 2 * seed)
        up = av.to_pseudo_obs(u_train)
        u_eval = np.clip(dgp.sample(eval_n, 2 * seed + 1), 1e-12, 1 - 1e-12)
        u_c = np.ascontiguousarray(u_eval)
        u_f = np.asfortranarray(u_eval)
        w = np.clip(rng.random((eval_n, d)), 1e-12, 1 - 1e-12)
        w_c = np.ascontiguousarray(w)
        w_f = np.asfortranarray(w)
        for method in methods:
            op_keys = {
                op: (
                    f"vine-eval|{dgp_name}|{d}|{train_n}|{seed}|{method}|{op}|"
                    f"{eval_n}|{args.eval_threads}|{reps}"
                )
                for op in VINE_EVAL_OPS
            }
            if all(k in log.done for k in op_keys.values()):
                continue
            try:
                model, fit_s, kind = fit_vine(
                    method, up, M, args.criterion, args.pv_tree_criterion
                )
                for op in VINE_EVAL_OPS:
                    key = op_keys[op]
                    if key in log.done:
                        continue
                    timing = timed(
                        lambda op=op: _vine_eval_call(
                            model,
                            kind,
                            op,
                            u_c,
                            u_f,
                            w_c,
                            w_f,
                            eval_n,
                            seed + 1,
                            args.eval_threads,
                        ),
                        reps,
                    )
                    row = {
                        "key": key,
                        "suite": "vine-eval",
                        "dgp": dgp_name,
                        "d": d,
                        "n": train_n,
                        "seed": seed,
                        "data_seed": 2 * seed,
                        "structure": "fixed",
                        "structure_seed": None,
                        "method": method,
                        "operation": op,
                        "eval_n": eval_n,
                        "eval_threads": args.eval_threads,
                        "reps": reps,
                        "fit_s": fit_s,
                        "fit_threads": 1,
                        "npars": float(model.npars),
                        "families": _family_counts_vine(model),
                        "matrix": _matrix_list(model.matrix),
                        "selection_criterion": args.criterion,
                        "tree_criterion": "none (fixed matrix)",
                        **timing,
                    }
                    log.write(row)
            except Exception as e:
                for op in VINE_EVAL_OPS:
                    key = op_keys[op]
                    if key not in log.done:
                        log.write(
                            {
                                "key": key,
                                "suite": "vine-eval",
                                "dgp": dgp_name,
                                "d": d,
                                "n": train_n,
                                "seed": seed,
                                "method": method,
                                "operation": op,
                                "eval_n": eval_n,
                                "eval_threads": args.eval_threads,
                                "reps": reps,
                                "error": f"{type(e).__name__}: {e}",
                            }
                        )


# ----------------------------------------------------------------------------- report


def _table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None):
    if aligns is None:
        aligns = ["<"] * len(headers)
    widths = [len(h) for h in headers]
    for row in rows:
        for j, cell in enumerate(row):
            widths[j] = max(widths[j], len(str(cell)))
    lines = []
    fmt = lambda cells: "  ".join(  # noqa: E731
        f"{str(c):{aligns[j]}{widths[j]}}" for j, c in enumerate(cells)
    )
    lines.append(fmt(headers))
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append(fmt(row))
    return lines


def _ordered_methods(rows: list[dict], order: list[str]) -> list[str]:
    present = {r["method"] for r in rows if "method" in r}
    out = [m for m in order if m in present]
    out += sorted(present - set(out))
    return out


def render_report(paths: list[str], out: str | None = None, echo: bool = True) -> str:
    lines_in = []
    for path in paths:
        with open(path) as f:
            lines_in.extend(line for line in f if line.strip())
    recs = [json.loads(line) for line in lines_in]
    meta = next((r for r in recs if r.get("meta")), {})
    rows = [r for r in recs if not r.get("meta")]
    by_suite: dict[str, list[dict]] = {}
    for r in rows:
        by_suite.setdefault(r.get("suite", "unknown"), []).append(r)
    out_lines: list[str] = []
    add = out_lines.append
    add("atomvine benchmark suite v2 (issue #16)")
    if meta:
        m = meta.get("machine", meta)
        add(
            f"machine: {m.get('cpu')} ({m.get('cores')} logical CPUs), "
            f"{m.get('platform')}, Python {m.get('python')}, "
            f"atomvine {m.get('atomvine')}, pyvinecopulib {m.get('pyvinecopulib')}, "
            f"kernels {m.get('kernels')}"
        )
        cfg = meta.get("config")
        if cfg:
            add(f"run config: {json.dumps(cfg, sort_keys=True)}")
    add(
        "Timings: one thread per fit; vine-fixed/shapes jobs use the configured worker pool; "
        "evaluation timings are sequential and single-thread by default."
    )

    # ----- shapes
    shape_rows = [r for r in by_suite.get("shapes", []) if "kl" in r]
    if shape_rows:
        add(
            "\n== Pair-copula odd shapes: KL(true || fit) in nats, mean over seeds "
            "(lower is better)"
        )
        methods = _ordered_methods(shape_rows, PAIR_METHOD_ORDER)
        shape_order = [s.name for s in odd_shapes.SHAPES]
        shapes = [s for s in shape_order if any(r["shape"] == s for r in shape_rows)]
        ns = sorted({r["n"] for r in shape_rows})
        rows_t = []
        for shape in shapes:
            for n in ns:
                cells = [shape, str(n)]
                for method in methods:
                    vals = [
                        r["kl"]
                        for r in shape_rows
                        if r["shape"] == shape and r["n"] == n and r["method"] == method
                    ]
                    cells.append(f"{np.mean(vals):.4f}" if vals else "")
                rows_t.append(cells)
        out_lines.extend(
            _table(["shape", "n", *methods], rows_t, ["<", ">", *(">" * len(methods))])
        )
        nmax = max(ns)
        add("\nMedian fit time (s) at the largest n:")
        fit_rows = []
        for method in methods:
            vals = [r["fit_s"] for r in shape_rows if r["n"] == nmax and r["method"] == method]
            if vals:
                fit_rows.append([method, f"{np.median(vals):.4f}"])
        out_lines.extend(_table(["method", "median_s"], fit_rows, ["<", ">"]))

    # ----- pair-eval
    pe_rows = [r for r in by_suite.get("pair-eval", []) if "median_s" in r]
    if pe_rows:
        add("\n== Pair-level evaluation timings: ms per 100k points (median over cases and reps)")
        methods = _ordered_methods(pe_rows, PAIR_METHOD_ORDER)
        ops = [op for op in PAIR_EVAL_OPS if any(r["operation"] == op for r in pe_rows)]
        rows_t = []
        for method in methods:
            cells = [method]
            for op in ops:
                rs = [
                    r["median_s"] * (100_000.0 / r["eval_n"]) * 1e3
                    for r in pe_rows
                    if r["method"] == method and r["operation"] == op
                ]
                cells.append(f"{np.median(rs):.3f}" if rs else "")
            fit_vals = [
                r["fit_s"]
                for r in pe_rows
                if r["method"] == method and r["operation"] == ops[0]
            ]
            cells.append(f"{np.median(fit_vals):.4f}" if fit_vals else "")
            rows_t.append(cells)
        headers = ["method", *ops, "fit_s"]
        out_lines.extend(
            _table(headers, rows_t, ["<", *(">" * len(ops)), ">"])
        )
        add(
            f"threads: eval_threads={pe_rows[0].get('eval_threads')}; "
            f"eval_n={pe_rows[0].get('eval_n')}; per-case rows in JSONL."
        )

    # ----- vine-fixed
    vf_rows = [r for r in by_suite.get("vine-fixed", []) if "kl" in r]
    if vf_rows:
        add(
            "\n== Vine fits: structure fixed (true/natural matrix), random R-vine, or Dissmann "
            "selection (atomvine loglik MST vs pyvinecopulib tree criterion; both reported).\n"
            "Each cell is KL (millinats/obs) / median fit time (s)."
        )
        methods = _ordered_methods(vf_rows, VINE_METHOD_ORDER)
        structures = []
        for s in ("fixed", "random", "dissmann"):
            if any(r["structure"] == s for r in vf_rows):
                structures.append(s)
        for structure in structures:
            for dgp_name in sorted({r["dgp"] for r in vf_rows if r["structure"] == structure}):
                for d in sorted(
                    {
                        r["d"]
                        for r in vf_rows
                        if r["structure"] == structure and r["dgp"] == dgp_name
                    }
                ):
                    subset = [
                        r
                        for r in vf_rows
                        if r["structure"] == structure
                        and r["dgp"] == dgp_name
                        and r["d"] == d
                    ]
                    ns = sorted({r["n"] for r in subset})
                    add(f"\nstructure={structure} dgp={dgp_name} d={d}")
                    if structure == "dissmann":
                        crits = sorted(
                            {r["tree_criterion"] for r in subset if "tree_criterion" in r}
                        )
                        add(f"tree criterion by method: {', '.join(crits)} (pair criterion "
                            f"{subset[0].get('selection_criterion')})")
                    rows_t = []
                    for n in ns:
                        cells = [str(n)]
                        for method in methods:
                            rs = [
                                r
                                for r in subset
                                if r["n"] == n and r["method"] == method and "kl" in r
                            ]
                            if not rs:
                                cells.append("")
                                continue
                            kl = 1e3 * float(np.mean([r["kl"] for r in rs]))
                            fs = float(np.median([r["fit_s"] for r in rs]))
                            cells.append(f"{kl:7.1f} / {fs:7.3f} [{len(rs)}]")
                        rows_t.append(cells)
                    out_lines.extend(
                        _table(["n", *methods], rows_t, [">", *(">" * len(methods))])
                    )
        errs = [r for r in by_suite.get("vine-fixed", []) if "error" in r]
        if errs:
            add(f"\n{len(errs)} failed vine-fixed fits, e.g. {errs[0]['key']}: {errs[0]['error']}")

    # ----- vine-eval
    ve_rows = [r for r in by_suite.get("vine-eval", []) if "median_s" in r]
    if ve_rows:
        add(
            "\n== Vine-level evaluation timings: seconds per eval_n (median over reps; "
            "lower is better)"
        )
        methods = _ordered_methods(ve_rows, VINE_METHOD_ORDER)
        for dgp_name in sorted({r["dgp"] for r in ve_rows}):
            subset = [r for r in ve_rows if r["dgp"] == dgp_name]
            add(f"\ndgp={dgp_name} d={subset[0]['d']} train_n={subset[0]['n']} "
                f"eval_n={subset[0]['eval_n']} eval_threads={subset[0].get('eval_threads')}")
            ops = [op for op in VINE_EVAL_OPS if any(r["operation"] == op for r in subset)]
            rows_t = []
            for method in methods:
                cells = [method]
                for op in ops:
                    rs = [
                        r["median_s"]
                        for r in subset
                        if r["method"] == method and r["operation"] == op
                    ]
                    cells.append(f"{np.mean(rs):.5f}" if rs else "")
                fit_vals = [
                    r["fit_s"]
                    for r in subset
                    if r["method"] == method and r["operation"] == ops[0]
                ]
                cells.append(f"{np.mean(fit_vals):.4f}" if fit_vals else "")
                rows_t.append(cells)
            headers = ["method", *ops, "fit_s"]
            out_lines.extend(_table(headers, rows_t, ["<", *(">" * (len(ops) + 1))]))

    for suite in ("shapes", "pair-eval", "vine-fixed", "vine-eval"):
        errs = [
            r
            for r in by_suite.get(suite, [])
            if "error" in r and not (suite == "vine-fixed" and "kl" in r)
        ]
        if errs and suite != "vine-fixed":
            add(f"\n{suite}: {len(errs)} failed rows, e.g. {errs[0]['key']}: {errs[0]['error']}")

    text = "\n".join(out_lines) + "\n"
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text)
    if echo:
        print(text)
    return text


# ----------------------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--suite",
        default="all",
        help="comma-separated from: shapes,pair-eval,vine-fixed,vine-eval (or all)",
    )
    ap.add_argument("--out", default="benchmarks/results/suite_v2.jsonl")
    ap.add_argument(
        "--threads",
        type=int,
        default=os.cpu_count() or 1,
        help="worker processes for shapes/vine-fixed (one thread per fit)",
    )
    ap.add_argument("--quick", action="store_true", help="small CI-friendly grid")
    ap.add_argument("--overwrite", action="store_true", help="truncate --out before running")
    ap.add_argument(
        "--methods",
        default=None,
        help="comma-separated method names (default depends on --quick)",
    )
    ap.add_argument("--shape-set", choices=sorted(odd_shapes.SHAPE_SETS), default="all")
    ap.add_argument("--shape-n", default=None, help="comma-separated n for the shapes suite")
    ap.add_argument("--shape-seeds", type=int, default=None, help="seeds for the shapes suite")
    ap.add_argument("--shape-n-test", type=int, default=None)
    ap.add_argument("--dgps", default="gauss-ar1,gauss-mixture,param-vine")
    ap.add_argument("--d", default=None, help="comma-separated dimensions for vine-fixed")
    ap.add_argument("--n", default=None, help="comma-separated sample sizes for vine-fixed")
    ap.add_argument("--reps", type=int, default=None, help="dataset seeds/replications")
    ap.add_argument("--n-test", type=int, default=None, help="held-out points for vine-fixed")
    ap.add_argument(
        "--structures",
        default="fixed,random,dissmann",
        help="comma-separated from: fixed,random,dissmann",
    )
    ap.add_argument(
        "--criterion",
        choices=["aic", "bic", "loglik"],
        default="aic",
        help="pair-copula family / independence criterion (same for all methods)",
    )
    ap.add_argument(
        "--pv-tree-criterion",
        choices=["tau", "rho", "hoeffd", "mcor", "cxi", "joe"],
        default="tau",
        help="pyvinecopulib structure-selection tree criterion for Dissmann rows",
    )
    ap.add_argument("--pair-n", type=int, default=None, help="training n for pair-eval")
    ap.add_argument("--pair-seed", type=int, default=0)
    ap.add_argument(
        "--eval-n",
        "--m",
        dest="eval_n",
        type=int,
        default=None,
        help="evaluation sample size for pair-eval/vine-eval",
    )
    ap.add_argument("--eval-reps", type=int, default=None)
    ap.add_argument("--eval-threads", type=int, default=1)
    ap.add_argument("--eval-d", type=int, default=None, help="dimension for vine-eval")
    ap.add_argument("--eval-train-n", type=int, default=None)
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument(
        "--vine-eval-dgps",
        default=None,
        help="comma-separated DGPs for vine-eval (default: gauss-ar1,param-vine; quick gauss-ar1)",
    )
    ap.add_argument(
        "--report",
        nargs="+",
        metavar="JSONL",
        help="render a report from existing JSONL file(s) and exit",
    )
    ap.add_argument("--report-out", default=None, help="write a report after running")
    return ap


def main(argv=None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.report:
        render_report(args.report, out=args.report_out, echo=True)
        return
    args.d_explicit = args.d is not None
    if args.d is None:
        args.d = "5" if args.quick else "5,8"
    if args.vine_eval_dgps is None:
        args.vine_eval_dgps = "gauss-ar1" if args.quick else "gauss-ar1,param-vine"
    explicit_methods = (
        [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods else None
    )
    pair_methods = explicit_methods or (QUICK_METHODS if args.quick else DEFAULT_METHODS)
    vine_methods = explicit_methods or (QUICK_METHODS if args.quick else DEFAULT_VINE_METHODS)
    log = Log(Path(args.out), overwrite=args.overwrite)
    meta = {
        "suite_version": 2,
        "machine": machine(),
        "config": {
            "quick": args.quick,
            "threads": args.threads,
            "methods": explicit_methods,
            "pair_methods_default": pair_methods,
            "vine_methods_default": vine_methods,
            "shape_set": args.shape_set,
            "shape_n": args.shape_n,
            "shape_seeds": args.shape_seeds,
            "shape_n_test": args.shape_n_test,
            "dgps": args.dgps,
            "d": args.d,
            "n": args.n,
            "reps": args.reps,
            "structures": args.structures,
            "criterion": args.criterion,
            "pv_tree_criterion": args.pv_tree_criterion,
            "eval_n": args.eval_n,
            "eval_reps": args.eval_reps,
            "eval_threads": args.eval_threads,
            "eval_d": args.eval_d,
            "eval_train_n": args.eval_train_n,
            "vine_eval_dgps": args.vine_eval_dgps,
        },
    }
    log.write_meta(meta)
    Path(args.out).with_suffix(".machine.json").write_text(
        json.dumps(meta["machine"], indent=2) + "\n"
    )
    suites = (
        ["shapes", "pair-eval", "vine-fixed", "vine-eval"]
        if args.suite == "all"
        else [s.strip() for s in args.suite.split(",") if s.strip()]
    )
    for suite in suites:
        if suite == "shapes":
            ms = validate_methods(pair_methods, "shapes")
            run_shapes(log, args, ms, args.quick)
        elif suite == "pair-eval":
            ms = validate_methods(pair_methods, "pair-eval")
            run_pair_eval(log, args, ms, args.quick)
        elif suite == "vine-fixed":
            ms = validate_methods(vine_methods, "vine-fixed")
            run_vine_fixed(log, args, ms, args.quick)
        elif suite == "vine-eval":
            ms = validate_methods(vine_methods, "vine-eval")
            run_vine_eval(log, args, ms, args.quick)
        else:
            raise SystemExit(f"unknown suite {suite!r}")
    if args.report_out:
        render_report([args.out], out=args.report_out, echo=False)
        print(f"wrote report to {args.report_out}", flush=True)


if __name__ == "__main__":
    main()
