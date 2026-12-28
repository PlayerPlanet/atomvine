"""Bivariate accuracy on copulas with unusual shapes: copulas of Gaussian-mixture distributions.

Prompted by Thomas Nagler's review question (2026-12): TLL is designed to handle copulas such
as those of Gaussian mixtures (cf. Nagler, arXiv:1603.04229, Section 5). Is a total-degree-8
Hermite expansion with tail atoms flexible enough for them?

For a bivariate Gaussian mixture (X, Y) the copula density is known in closed form at the
latent point: log c(F1(x), F2(y)) = log f(x, y) - log f1(x) - log f2(y), where f1, f2 are
one-dimensional Gaussian mixtures. So we sample (x, y), map to u = (F1(x), F2(y)), and score
every fit against the true log-density on a large held-out sample.

Metric: KL(true || fit) estimated as mean(log c_true - log c_fit) on held-out data (nats; lower is
better, 0 is perfect). Fit time is recorded too.

Methods:
  atomvine        default controls (penalised fit)
  atomvine-mle    penalty=0: isolates the approximation error of the degree-8 family (large n)
  tll-constant    pyvinecopulib TLL, nonparametric_method="constant" (the library default)
  tll-quadratic   pyvinecopulib TLL, nonparametric_method="quadratic"
  tll-linear      pyvinecopulib TLL, nonparametric_method="linear"
  tll-*-g15/g60   TLL with interpolation grid size 15 / 60 (default 30)
  par-itau        pyvinecopulib one- and two-parameter families, parametric_method="itau"
  sink4           atomvine.experimental.Sink4Bicop (research preview), fixed penalty lam=3, q=4
  sink4-auto      the same with the (lam, q) penalty chosen by AIC

The shapes are the six Gaussian mixtures of the original benchmark plus Mixture I--III of
arXiv:1603.04229 (Nagler, kdecopula), selected with --shape-set core|paper|all.

Usage:
  python benchmarks/odd_shapes.py --out benchmarks/results/odd_shapes.jsonl [--quick]
  python benchmarks/odd_shapes.py --methods sink4,sink4-auto \
      --out benchmarks/results/odd_shapes_sink4.jsonl
  python benchmarks/odd_shapes.py --report benchmarks/results/odd_shapes.jsonl \
      benchmarks/results/odd_shapes_sink4.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import logsumexp

import atomvine as av

try:
    import pyvinecopulib as pv
except ImportError:  # the atomvine-only methods still run
    pv = None


# ----------------------------------------------------------------------------- shapes


@dataclass
class Mixture2:
    """Bivariate Gaussian mixture: weights (K,), means (K, 2), covariances (K, 2, 2)."""

    name: str
    note: str
    w: np.ndarray
    mu: np.ndarray
    cov: np.ndarray
    source: str = "Gaussian mixture"

    def sample_latent(self, n: int, rng: np.random.Generator) -> np.ndarray:
        k = rng.choice(len(self.w), size=n, p=self.w)
        L = np.linalg.cholesky(self.cov)
        z = rng.standard_normal((n, 2))
        return self.mu[k] + np.einsum("nij,nj->ni", L[k], z)

    def _marg_logpdf(self, x: np.ndarray, j: int) -> np.ndarray:
        sd = np.sqrt(self.cov[:, j, j])
        lp = stats.norm.logpdf(x[:, None], self.mu[None, :, j], sd[None, :])
        return logsumexp(lp + np.log(self.w)[None, :], axis=1)

    def _marg_cdf(self, x: np.ndarray, j: int) -> np.ndarray:
        sd = np.sqrt(self.cov[:, j, j])
        return stats.norm.cdf(x[:, None], self.mu[None, :, j], sd[None, :]) @ self.w

    def joint_logpdf(self, xy: np.ndarray) -> np.ndarray:
        lp = np.stack(
            [
                stats.multivariate_normal(self.mu[k], self.cov[k]).logpdf(xy)
                for k in range(len(self.w))
            ],
            axis=1,
        )
        return logsumexp(lp + np.log(self.w)[None, :], axis=1)

    def sample(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns u (n, 2) on the copula scale and the true copula log-density at u."""
        xy = self.sample_latent(n, np.random.default_rng(seed))
        u = np.column_stack([self._marg_cdf(xy[:, 0], 0), self._marg_cdf(xy[:, 1], 1)])
        lc = self.joint_logpdf(xy) - self._marg_logpdf(xy[:, 0], 0) - self._marg_logpdf(xy[:, 1], 1)
        return np.clip(u, 1e-12, 1 - 1e-12), lc


def _cov(s1: float, s2: float, rho: float) -> np.ndarray:
    return np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]])


def _mix(name, note, comps, source="Gaussian mixture"):
    w = np.array([c[0] for c in comps], float)
    return Mixture2(
        name,
        note,
        w / w.sum(),
        np.array([c[1] for c in comps], float),
        np.array([_cov(*c[2]) for c in comps], float),
        source,
    )


CORE_SHAPES = [
    _mix(
        "x-shape",
        "0.5 N(0, rho=.8) + 0.5 N(0, rho=-.8): tau = 0, strong non-monotone dependence",
        [(0.5, (0, 0), (1, 1, 0.8)), (0.5, (0, 0), (1, 1, -0.8))],
    ),
    _mix(
        "bimodal-diag",
        "two clusters on the diagonal, opposite local dependence",
        [(0.5, (-1.5, -1.5), (1, 1, 0.3)), (0.5, (1.5, 1.5), (1, 1, -0.3))],
    ),
    _mix(
        "anti-clusters",
        "two clusters on the anti-diagonal, positive local dependence",
        [(0.5, (-2, 2), (1, 1, 0.6)), (0.5, (2, -2), (1, 1, 0.6))],
    ),
    _mix(
        "three-cluster",
        "three well-separated clusters in a triangle",
        [
            (1 / 3, (-2.5, -1.5), (1, 1, 0.0)),
            (1 / 3, (2.5, -1.5), (1, 1, 0.0)),
            (1 / 3, (0, 2.5), (1, 1, 0.0)),
        ],
    ),
    _mix(
        "scale-mix",
        "0.7 N(0, rho=.7) + 0.3 wide N(0, sd=3, rho=-.5): tails disagree with the bulk",
        [(0.7, (0, 0), (1, 1, 0.7)), (0.3, (0, 0), (3, 3, -0.5))],
    ),
    _mix(
        "unequal-blobs",
        "big weak cluster plus a small tight off-centre cluster",
        [(0.85, (0, 0), (1, 1, 0.2)), (0.15, (2.2, 2.2), (0.3, 0.3, 0.9))],
    ),
]

# Mixture I--III of arXiv:1603.04229 (Nagler, kdecopula), Section 5.
# Parameters transcribed from the simulation script linked in the paper:
# variance 0.5 in each margin, Gaussian components with the given correlations.
_KC = "arXiv:1603.04229"
_S = 0.5**0.5
PAPER_SHAPES = [
    _mix(
        "mixture-1",
        "arXiv:1603.04229 Mixture I: two blobs with local correlations 0.3 and 0.8",
        [
            (0.5, (0.0, -1.5), (_S, _S, 0.3)),
            (0.5, (1.0, 1.0), (_S, _S, 0.8)),
        ],
        source=_KC,
    ),
    _mix(
        "mixture-2",
        "arXiv:1603.04229 Mixture II: three blobs with correlations -0.8, 0.2 and 0.8",
        [
            (2 / 5, (0.0, -1.0), (_S, _S, -0.8)),
            (2 / 5, (0.0, 1.0), (_S, _S, 0.2)),
            (1 / 5, (2.0, 1.0), (_S, _S, 0.8)),
        ],
        source=_KC,
    ),
    _mix(
        "mixture-3",
        "arXiv:1603.04229 Mixture III: anti-diagonal blobs, both locally strongly positive",
        [
            (0.5, (1.0, -1.0), (_S, _S, 0.6)),
            (0.5, (-1.0, 1.0), (_S, _S, 0.6)),
        ],
        source=_KC,
    ),
]
SHAPE_SETS = {"core": CORE_SHAPES, "paper": PAPER_SHAPES, "all": CORE_SHAPES + PAPER_SHAPES}
SHAPES = SHAPE_SETS["all"]


# ----------------------------------------------------------------------------- methods


_PAR_ITAU_FAMILIES = None


def parametric_itau_families():
    """One- and two-parameter families (no Tawn), including independence."""
    global _PAR_ITAU_FAMILIES
    if _PAR_ITAU_FAMILIES is None:
        parametric = getattr(getattr(pv, "families", pv), "parametric", None) or pv.parametric
        _PAR_ITAU_FAMILIES = [
            f
            for f in parametric
            if f != pv.BicopFamily.tawn and pv.Bicop(family=f).npars <= 2
        ]
    return _PAR_ITAU_FAMILIES


def _par_itau_controls():
    return pv.FitControlsBicop(
        family_set=parametric_itau_families(), parametric_method="itau"
    )


#: name -> (nonparametric_method, nonparametric_grid_size) for the pyvinecopulib TLL family.
TLL_VARIANTS = {
    "tll-constant": ("constant", 30),
    "tll-linear": ("linear", 30),
    "tll-quadratic": ("quadratic", 30),
    "tll-constant-g15": ("constant", 15),
    "tll-quadratic-g15": ("quadratic", 15),
    "tll-constant-g60": ("constant", 60),
    "tll-quadratic-g60": ("quadratic", 60),
}
TLL_EXTRA_METHODS = [
    "tll-linear",
    "tll-constant-g15",
    "tll-quadratic-g15",
    "tll-constant-g60",
    "tll-quadratic-g60",
]
METHODS = ["atomvine", "atomvine-mle", "tll-constant", "tll-quadratic", "par-itau"]
SINK4_METHODS = ["sink4", "sink4-auto"]
ALL_METHODS = [
    "atomvine",
    "atomvine-mle",
    "tll-constant",
    "tll-quadratic",
    *TLL_EXTRA_METHODS,
    "par-itau",
    *SINK4_METHODS,
]


def fit(method: str, u: np.ndarray):
    if method in SINK4_METHODS:
        from atomvine.experimental import FitControlsSink4, Sink4Bicop

        controls = FitControlsSink4(auto=method == "sink4-auto")
        return Sink4Bicop.from_data(u, controls=controls)
    if method == "atomvine":
        return av.Bicop.from_data(u)
    if method == "atomvine-mle":
        return av.Bicop.from_data(u, controls=av.FitControlsBicop(penalty=0.0))
    if pv is None:
        raise RuntimeError("pyvinecopulib not installed")
    if method in TLL_VARIANTS:
        nm, grid = TLL_VARIANTS[method]
        c = pv.FitControlsBicop(
            family_set=[pv.BicopFamily.tll],
            nonparametric_method=nm,
            nonparametric_grid_size=grid,
        )
    elif method == "par-itau":
        c = _par_itau_controls()
    else:
        raise ValueError(method)
    return pv.Bicop.from_data(u, controls=c)


def logdens(m, u: np.ndarray) -> np.ndarray:
    if isinstance(m, av.Bicop) or getattr(m, "family", None) == "sink4":
        return m.logpdf(u)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.maximum(m.pdf(u), 1e-300))


def _chosen(m):
    if isinstance(m, av.Bicop):
        return None
    if getattr(m, "family", None) == "sink4":
        penalty = m.penalty
        return None if penalty is None else f"lam={penalty[0]:g},q={penalty[1]:g}"
    return str(m.family)


# ----------------------------------------------------------------------------- run / report


def run(
    out: str, quick: bool, methods: list[str] | None = None, shape_set: str = "all"
) -> None:
    if methods is None:
        methods = METHODS
    unknown = [m for m in methods if m not in ALL_METHODS]
    if unknown:
        raise ValueError(f"unknown method(s): {', '.join(unknown)}")
    if shape_set not in SHAPE_SETS:
        raise ValueError(f"unknown shape set: {shape_set!r}")
    ns = [500, 2_000, 10_000] if quick else [500, 2_000, 10_000, 100_000]
    seeds = range(2 if quick else 5)
    n_test = 20_000 if quick else 100_000
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {json.loads(line)["key"] for line in f if line.strip()}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "a") as f:
        for shape in SHAPE_SETS[shape_set]:
            for seed in seeds:
                ut, lt = shape.sample(n_test, 10_000 + seed)
                for n in ns:
                    u, _ = shape.sample(n, seed + 1)
                    up = av.to_pseudo_obs(u)
                    for method in methods:
                        if method == "atomvine-mle" and n < 10_000:
                            continue  # unpenalised fits only make sense where n is large
                        key = f"{shape.name}|{n}|{seed}|{method}"
                        if key in done:
                            continue
                        t0 = time.perf_counter()
                        try:
                            m = fit(method, up)
                            secs = time.perf_counter() - t0
                            lf = logdens(m, ut)
                            ok = np.isfinite(lf)
                            rec = {
                                "kl": float(np.mean(lt[ok] - lf[ok])),
                                "nonfinite": int((~ok).sum()),
                                "fit_s": secs,
                                "chosen": _chosen(m),
                            }
                        except Exception as e:  # record and keep going
                            rec = {"error": f"{type(e).__name__}: {e}"}
                        rec.update(
                            key=key,
                            shape=shape.name,
                            source=shape.source,
                            n=n,
                            seed=seed,
                            method=method,
                        )
                        f.write(json.dumps(rec) + "\n")
                        f.flush()
                        print(key, {k: rec.get(k) for k in ("kl", "fit_s", "error")}, flush=True)


def report(paths: list[str] | str) -> None:
    if isinstance(paths, str):
        paths = [paths]
    lines = []
    for path in paths:
        with open(path) as f:
            lines.extend(line for line in f if line.strip())
    rows = [r for r in map(json.loads, lines) if "kl" in r]
    present = {r["method"] for r in rows}
    methods = [m for m in ALL_METHODS if m in present]
    shapes = list(dict.fromkeys(r["shape"] for r in rows))
    ns = sorted({r["n"] for r in rows})
    print("KL(true || fit) in nats, mean over seeds (lower is better)\n")
    hdr = f"{'shape':<15}{'n':>8} " + "".join(f"{m:>15}" for m in methods)
    print(hdr)
    print("-" * len(hdr))
    for s in shapes:
        for n in ns:
            cells = []
            for m in methods:
                v = [r["kl"] for r in rows if r["shape"] == s and r["n"] == n and r["method"] == m]
                cells.append(f"{np.mean(v):>15.4f}" if v else f"{'':>15}")
            print(f"{s:<15}{n:>8} " + "".join(cells))
        print()
    print("Median fit time (s) at the largest n\n")
    nmax = ns[-1]
    for m in methods:
        v = [r["fit_s"] for r in rows if r["n"] == nmax and r["method"] == m]
        if v:
            print(f"  {m:<15}{np.median(v):10.4f}")
    errs = [json.loads(line) for line in lines if '"error"' in line]
    if errs:
        print(f"\n{len(errs)} failed fits, e.g. {errs[0]['key']}: {errs[0]['error']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="benchmarks/results/odd_shapes.jsonl")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--methods",
        default=",".join(METHODS),
        help="comma-separated, from: " + ", ".join(ALL_METHODS),
    )
    ap.add_argument(
        "--shape-set",
        choices=sorted(SHAPE_SETS),
        default="all",
        help="core (six Gaussian mixtures), paper (arXiv:1603.04229 Mixture I--III), or all",
    )
    ap.add_argument("--report", metavar="JSONL", nargs="+")
    a = ap.parse_args()
    if a.report:
        report(a.report)
    else:
        methods = [m.strip() for m in a.methods.split(",") if m.strip()]
        unknown = [m for m in methods if m not in ALL_METHODS]
        if unknown:
            ap.error("unknown method(s): " + ", ".join(unknown))
        run(a.out, a.quick, methods, a.shape_set)
