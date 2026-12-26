"""Vine-level benchmark with odd-shaped pair copulas (issue #14).

True model: an 8-dimensional D-vine (order 1..8) whose edges include the copulas of the
Gaussian mixtures from benchmarks/odd_shapes.py (PR #20), mixed with parametric copulas:

  tree 1   x-shape, bimodal-diag, anti-clusters, three-cluster, scale-mix, unequal-blobs,
           Student t (rho 0.6, nu 4)
  tree 2   Gaussian 0.5, Clayton 2, x-shape, Frank 5, Gumbel 1.8 rotated 90, bimodal-diag
  tree 3   Gaussian 0.3, Clayton 1, independence, three-cluster, independence
  trees 4+ independence

The mixture copulas are exact: densities from the joint and marginal mixture densities,
h-functions from the conditional Gaussian mixture, inverses by bisection. Samples come from
the inverse Rosenblatt transform of the true vine, and the true log-density is evaluated by
the same recursion, so the held-out KL divergence of every fit is known.

Every method fits the pair copulas of the TRUE structure (the same R-vine matrix is passed to
each), so the comparison isolates the pair-copula families:

  atoms8       atomvine, ATOMS8 edges (default controls)
  sink4        atomvine, family_set=("sink4",) (experimental)
  mixed-aic    atomvine, family_set=("atoms8", "sink4"), per-edge AIC choice
  tll          pyvinecopulib, family_set=[tll, indep] (nonparametric_method="constant")
  par-itau     pyvinecopulib, parametric families without Tawn, parametric_method="itau"

All methods choose independence per edge by AIC (pyvinecopulib's default criterion, and
atomvine's), run on one thread, and see the same pseudo-observations. Replicates run in
parallel processes (one thread each).

Usage:
  python benchmarks/vine_odd_shapes.py --out benchmarks/results/vine_odd_shapes.jsonl [--quick]
  python benchmarks/vine_odd_shapes.py --report benchmarks/results/vine_odd_shapes.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

import atomvine as av  # noqa: E402

warnings.simplefilter("ignore", FutureWarning)  # ExperimentalWarning, pyvinecopulib deprecations

try:
    import pyvinecopulib as pv
except ImportError:  # the atomvine methods still run
    pv = None

D = 8
METHODS = ["atoms8", "sink4", "mixed-aic", "tll", "par-itau"]


# ----------------------------------------------------------------------------- true model


@dataclass
class MixtureCopula:
    """Copula of a bivariate Gaussian mixture, first argument = X, second = Y."""

    name: str
    w: np.ndarray  # (K,)
    mu: np.ndarray  # (K, 2)
    sd: np.ndarray  # (K, 2)
    rho: np.ndarray  # (K,)

    def __post_init__(self) -> None:
        lo = (self.mu - 12 * self.sd).min(axis=0)
        hi = (self.mu + 12 * self.sd).max(axis=0)
        self._grid = [np.linspace(lo[j], hi[j], 40_001) for j in range(2)]
        self._cdf = [self.marg_cdf(g, j) for j, g in enumerate(self._grid)]

    def marg_cdf(self, x, j):
        return stats.norm.cdf((x[:, None] - self.mu[None, :, j]) / self.sd[None, :, j]) @ self.w

    def marg_logpdf(self, x, j):
        lp = stats.norm.logpdf(x[:, None], self.mu[None, :, j], self.sd[None, :, j])
        return logsumexp(lp + np.log(self.w)[None, :], axis=1)

    def marg_ppf(self, u, j):
        u = np.clip(u, 1e-15, 1 - 1e-15)
        x = np.interp(u, self._cdf[j], self._grid[j])
        for _ in range(3):  # Newton polish
            x = x - (self.marg_cdf(x, j) - u) / np.exp(self.marg_logpdf(x, j))
        return x

    def _cond(self, x, j):
        """Weights, means and sds of the conditional mixture of the other coordinate given x_j."""
        o = 1 - j
        lp = stats.norm.logpdf(x[:, None], self.mu[None, :, j], self.sd[None, :, j])
        lw = lp + np.log(self.w)[None, :]
        pi = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
        m = self.mu[None, :, o] + (self.rho * self.sd[:, o] / self.sd[:, j])[None, :] * (
            x[:, None] - self.mu[None, :, j]
        )
        s = (self.sd[:, o] * np.sqrt(1 - self.rho**2))[None, :]
        return pi, m, s

    def logpdf(self, U):
        x, y = self.marg_ppf(U[:, 0], 0), self.marg_ppf(U[:, 1], 1)
        lj = []
        for k in range(len(self.w)):
            cov = np.array(
                [
                    [self.sd[k, 0] ** 2, self.rho[k] * self.sd[k, 0] * self.sd[k, 1]],
                    [self.rho[k] * self.sd[k, 0] * self.sd[k, 1], self.sd[k, 1] ** 2],
                ]
            )
            lj.append(stats.multivariate_normal(self.mu[k], cov).logpdf(np.column_stack([x, y])))
        lj = logsumexp(np.column_stack(lj) + np.log(self.w)[None, :], axis=1)
        return lj - self.marg_logpdf(x, 0) - self.marg_logpdf(y, 1)

    def _h(self, given, other, j):
        x = self.marg_ppf(given, j)
        y = self.marg_ppf(other, 1 - j)
        pi, m, s = self._cond(x, j)
        return np.clip(np.sum(pi * stats.norm.cdf((y[:, None] - m) / s), axis=1), 0.0, 1.0)

    def _hinv(self, given, p, j):
        x = self.marg_ppf(given, j)
        pi, m, s = self._cond(x, j)
        lo = (m - 12 * s).min(axis=1)
        hi = (m + 12 * s).max(axis=1)
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            f = np.sum(pi * stats.norm.cdf((mid[:, None] - m) / s), axis=1)
            below = f < p
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return np.clip(self.marg_cdf(0.5 * (lo + hi), 1 - j), 0.0, 1.0)

    def hfunc1(self, U):  # P(V <= v | U = u)
        return self._h(U[:, 0], U[:, 1], 0)

    def hfunc2(self, U):  # P(U <= u | V = v)
        return self._h(U[:, 1], U[:, 0], 1)

    def hinv1(self, U):
        return self._hinv(U[:, 0], U[:, 1], 0)

    def hinv2(self, U):
        return self._hinv(U[:, 1], U[:, 0], 1)


def _mix(name, comps):
    w = np.array([c[0] for c in comps], float)
    return MixtureCopula(
        name,
        w / w.sum(),
        np.array([c[1] for c in comps], float),
        np.array([c[2][:2] for c in comps], float),
        np.array([c[2][2] for c in comps], float),
    )


# The six shapes of benchmarks/odd_shapes.py: (weight, mean, (sd_x, sd_y, rho)).
SHAPES = {
    "x-shape": [(0.5, (0, 0), (1, 1, 0.8)), (0.5, (0, 0), (1, 1, -0.8))],
    "bimodal-diag": [(0.5, (-1.5, -1.5), (1, 1, 0.3)), (0.5, (1.5, 1.5), (1, 1, -0.3))],
    "anti-clusters": [(0.5, (-2, 2), (1, 1, 0.6)), (0.5, (2, -2), (1, 1, 0.6))],
    "three-cluster": [
        (1 / 3, (-2.5, -1.5), (1, 1, 0.0)),
        (1 / 3, (2.5, -1.5), (1, 1, 0.0)),
        (1 / 3, (0, 2.5), (1, 1, 0.0)),
    ],
    "scale-mix": [(0.7, (0, 0), (1, 1, 0.7)), (0.3, (0, 0), (3, 3, -0.5))],
    "unequal-blobs": [(0.85, (0, 0), (1, 1, 0.2)), (0.15, (2.2, 2.2), (0.3, 0.3, 0.9))],
}


class PvCopula:
    """A pyvinecopulib Bicop with the same n x 2 interface."""

    def __init__(self, name, family, parameters, rotation=0):
        self.name = name
        par = np.asarray(parameters, float).reshape(-1, 1)
        self.b = pv.Bicop(family=family, parameters=par, rotation=rotation)

    def logpdf(self, U):
        return np.log(self.b.pdf(np.asfortranarray(U)))

    def hfunc1(self, U):
        return self.b.hfunc1(np.asfortranarray(U))

    def hfunc2(self, U):
        return self.b.hfunc2(np.asfortranarray(U))

    def hinv1(self, U):
        return self.b.hinv1(np.asfortranarray(U))

    def hinv2(self, U):
        return self.b.hinv2(np.asfortranarray(U))


class Indep:
    name = "indep"

    def logpdf(self, U):
        return np.zeros(U.shape[0])

    def hfunc1(self, U):
        return U[:, 1].copy()

    def hfunc2(self, U):
        return U[:, 0].copy()

    def hinv1(self, U):
        return U[:, 1].copy()

    def hinv2(self, U):
        return U[:, 0].copy()


def dvine_matrix(d: int = D) -> np.ndarray:
    """vinecopulib R-vine matrix of the D-vine on the order 1..d."""
    M = np.zeros((d, d), dtype=np.int64)
    for e in range(d - 1):
        M[d - 1 - e, e] = e + 1
        for t in range(d - 1 - e):
            M[t, e] = e + 2 + t
    M[0, d - 1] = d
    return M


def true_pair_copulas():
    """Pair copulas by (tree, column) in the matrix convention: first argument = diagonal var."""
    BF = pv.BicopFamily
    m = {k: _mix(k, v) for k, v in SHAPES.items()}
    trees = [
        [
            m["x-shape"],
            m["bimodal-diag"],
            m["anti-clusters"],
            m["three-cluster"],
            m["scale-mix"],
            m["unequal-blobs"],
            PvCopula("student", BF.student, [0.6, 4.0]),
        ],
        [
            PvCopula("gaussian", BF.gaussian, [0.5]),
            PvCopula("clayton", BF.clayton, [2.0]),
            m["x-shape"],
            PvCopula("frank", BF.frank, [5.0]),
            PvCopula("gumbel-r90", BF.gumbel, [1.8], rotation=90),
            m["bimodal-diag"],
        ],
        [
            PvCopula("gaussian", BF.gaussian, [0.3]),
            PvCopula("clayton", BF.clayton, [1.0]),
            Indep(),
            m["three-cluster"],
            Indep(),
        ],
    ]
    for t in range(3, D - 1):
        trees.append([Indep() for _ in range(D - 1 - t)])
    return {(t, e): c for t, tree in enumerate(trees) for e, c in enumerate(tree)}


class TrueVine:
    """Log-density and inverse Rosenblatt transform of a vine given by matrix and copulas."""

    def __init__(self, M, pcs):
        self.M, self.pcs, self.d = M, pcs, M.shape[0]
        d = self.d
        self.by_nodeset = {}
        for (t, e), c in pcs.items():
            a, b = int(M[d - 1 - e, e]) - 1, int(M[t, e]) - 1
            Dset = frozenset(int(x) - 1 for x in M[:t, e])
            self.by_nodeset[(a, Dset | {b})] = (c, a, b, Dset)
            self.by_nodeset[(b, Dset | {a})] = (c, a, b, Dset)

    def _cond(self, var, Dset, U, memo):
        if not Dset:
            return U[var]
        key = (var, Dset)
        if key not in memo:
            c, a, b, Dlow = self.by_nodeset[key]
            X = np.column_stack([self._cond(a, Dlow, U, memo), self._cond(b, Dlow, U, memo)])
            memo[key] = c.hfunc2(X) if var == a else c.hfunc1(X)
        return memo[key]

    def logpdf(self, u):
        U = {j: u[:, j] for j in range(self.d)}
        memo, out, d = {}, np.zeros(u.shape[0]), self.d
        for (t, e), c in self.pcs.items():
            if isinstance(c, Indep):
                continue
            a, b = int(self.M[d - 1 - e, e]) - 1, int(self.M[t, e]) - 1
            Dset = frozenset(int(x) - 1 for x in self.M[:t, e])
            X = np.column_stack([self._cond(a, Dset, U, memo), self._cond(b, Dset, U, memo)])
            out += c.logpdf(np.clip(X, 1e-15, 1 - 1e-15))
        return out

    def simulate(self, n, seed):
        d, M = self.d, self.M
        w = np.random.default_rng(seed).random((n, d))
        order = [(int(M[0, d - 1]) - 1, [])]
        for col in range(d - 2, -1, -1):
            x = int(M[d - 1 - col, col]) - 1
            order.append((x, [int(M[t, col]) - 1 for t in range(d - 1 - col)]))
        U, memo = {}, {}
        for x, partners in order:
            p = w[:, x].copy()
            for t in range(len(partners) - 1, -1, -1):
                y = partners[t]
                Dset = frozenset(partners[:t])
                c, a, b, _ = self.by_nodeset[(x, Dset | {y})]
                q = self._cond(y, Dset, U, memo)
                if x == a:
                    p = c.hinv2(np.column_stack([p, q]))
                else:
                    p = c.hinv1(np.column_stack([q, p]))
            U[x] = np.clip(p, 1e-15, 1 - 1e-15)
        return np.column_stack([U[j] for j in range(d)])


# ----------------------------------------------------------------------------- methods


def fit(method, up, M):
    if method in ("atoms8", "sink4", "mixed-aic"):
        fs = {"atoms8": ("atoms8",), "sink4": ("sink4",), "mixed-aic": ("atoms8", "sink4")}
        ctl = av.FitControlsVinecop(family_set=fs[method], num_threads=1)
        return av.Vinecop.from_data(up, ctl, matrix=M)
    if pv is None:
        raise RuntimeError("pyvinecopulib not installed")
    if method == "tll":
        ctl = pv.FitControlsVinecop(
            family_set=[pv.BicopFamily.tll, pv.BicopFamily.indep], num_threads=1
        )
    elif method == "par-itau":
        fams = [f for f in pv.families.parametric if f != pv.BicopFamily.tawn]
        ctl = pv.FitControlsVinecop(family_set=fams, parametric_method="itau", num_threads=1)
    else:
        raise ValueError(method)
    return pv.Vinecop.from_data(np.asfortranarray(up), ctl, matrix=M.astype(np.uint64))


def logdens(model, u):
    if isinstance(model, av.Vinecop):
        return model.logpdf(u, num_threads=1)
    with np.errstate(divide="ignore"):
        return np.log(np.maximum(model.pdf(np.asfortranarray(u), num_threads=1), 1e-300))


def describe(model):
    if isinstance(model, av.Vinecop):
        fams = sum(model.families, [])
        return {f: fams.count(f) for f in ("atoms8", "sink4", "indep")}
    fams = [str(model.get_family(t, e)) for t in range(D - 1) for e in range(D - 1 - t)]
    return {f.split(".")[-1]: fams.count(f) for f in sorted(set(fams))}


def job(args):
    n, seed, n_test, methods = args
    M = dvine_matrix()
    tv = TrueVine(M, true_pair_copulas())
    ut = tv.simulate(n_test, 100_000 + seed)
    lt = tv.logpdf(ut)
    up = av.to_pseudo_obs(tv.simulate(n, seed))
    recs = []
    for method in methods:
        t0 = time.perf_counter()
        try:
            m = fit(method, up, M)
            secs = time.perf_counter() - t0
            lf = logdens(m, ut)
            ok = np.isfinite(lf)
            rec = {
                "test_ll": float(np.mean(lf[ok])),
                "kl": float(np.mean(lt[ok] - lf[ok])),
                "nonfinite": int((~ok).sum()),
                "fit_s": secs,
                "families": describe(m),
            }
        except Exception as e:  # record and keep going
            rec = {"error": f"{type(e).__name__}: {e}"}
        rec.update(n=n, seed=seed, method=method, true_ll=float(np.mean(lt)))
        recs.append(rec)
    return recs


def run(out, quick, workers):
    plan = [(2_000, s) for s in range(3 if quick else 5)] + [(10_000, s) for s in range(3)]
    if not quick:
        plan += [(100_000, s) for s in range(2)]
    n_test = 20_000 if quick else 100_000
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    meta = {
        "meta": True,
        "machine": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "atomvine": av.__version__,
        "kernels": av.kernel_name(),
        "pyvinecopulib": getattr(pv, "__version__", None),
        "n_test": n_test,
    }
    with open(out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        jobs = [(n, s, n_test, METHODS) for n, s in plan]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for recs in ex.map(job, jobs):
                for r in recs:
                    f.write(json.dumps(r) + "\n")
                    print({k: r.get(k) for k in ("n", "seed", "method", "kl", "fit_s", "error")})
                f.flush()


def report(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    meta = next((r for r in rows if r.get("meta")), {})
    rows = [r for r in rows if not r.get("meta")]
    print("8-d D-vine with odd-shaped edges; true structure given to every method.")
    print(f"machine: {meta.get('machine')} ({meta.get('platform')}), one thread per fit")
    print(f"held-out n = {meta.get('n_test')}; mean over seeds (number of seeds in brackets)\n")
    print(
        f"{'n':>7} {'method':<10} {'test ll/obs':>12} {'KL (mnats)':>11} {'fit (s)':>9}"
        f"  edges chosen"
    )
    for n in sorted({r["n"] for r in rows}):
        truth = np.mean([r["true_ll"] for r in rows if r["n"] == n and "true_ll" in r])
        print(f"{n:>7} {'(truth)':<10} {truth:12.4f}")
        for m in METHODS:
            rs = [r for r in rows if r["n"] == n and r["method"] == m and "kl" in r]
            errs = [r for r in rows if r["n"] == n and r["method"] == m and "error" in r]
            if not rs:
                if errs:
                    print(f"{n:>7} {m:<10} error: {errs[0]['error'][:60]}")
                continue
            ll = np.mean([r["test_ll"] for r in rs])
            kl = 1e3 * np.mean([r["kl"] for r in rs])
            sd = 1e3 * np.std([r["kl"] for r in rs])
            fs = np.mean([r["fit_s"] for r in rs])
            fam = {}
            for r in rs:
                for k, v in r["families"].items():
                    fam[k] = fam.get(k, 0) + v / len(rs)
            fam_s = ", ".join(f"{k} {v:.1f}" for k, v in sorted(fam.items()) if v)
            print(f"{n:>7} {m:<10} {ll:12.4f} {kl:7.1f} +-{sd:<5.1f}{fs:8.2f}  [{len(rs)}] {fam_s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--report")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.report:
        report(a.report)
    else:
        run(a.out or "benchmarks/results/vine_odd_shapes.jsonl", a.quick, a.workers)
