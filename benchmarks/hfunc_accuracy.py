"""Accuracy and cost of the h-function tables against the exact (quadrature) h-functions.

    # with the current atomvine: fit the copula set, save exact values, report table errors
    python benchmarks/hfunc_accuracy.py --save out/hfunc_ref.npz
    # with any atomvine version (e.g. 0.1.0): table errors against the saved exact values
    python benchmarks/hfunc_accuracy.py --ref out/hfunc_ref.npz
    # check the exact path itself against scipy adaptive quadrature
    python benchmarks/hfunc_accuracy.py --ref out/hfunc_ref.npz --scipy
    # table build and evaluation times
    python benchmarks/hfunc_accuracy.py --ref out/hfunc_ref.npz --timing

h-functions are normalised conditional CDFs, h(v | u) = int_0^v c(u, t) dt / int_0^1 c(u, t) dt.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy import integrate, stats

import atomvine as av

ULO = stats.norm.cdf(-3.5)
EDGE = [1e-6, 1e-4, ULO, 1e-3, 5e-3, 0.02, 0.05, 0.1, 0.3, 0.5]
EDGE = EDGE + [1 - x for x in EDGE[::-1][1:]]


def points(seed: int = 0) -> np.ndarray:
    """Corner-heavy evaluation points: all pairs of EDGE values plus random points."""
    g = np.array(EDGE)
    uu, vv = np.meshgrid(g, g, indexing="ij")
    grid = np.column_stack([uu.ravel(), vv.ravel()])
    rng = np.random.default_rng(seed)
    rand = rng.random((400, 2))
    near = stats.norm.cdf(rng.uniform(-4.0, 4.0, (200, 2)))  # uniform in normal scores
    return np.ascontiguousarray(np.vstack([grid, rand, near]))


def t3_sample(n: int = 20_000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky([[1, 0.7], [0.7, 1]])
    x = (rng.standard_normal((n, 2)) @ L.T) / np.sqrt(rng.chisquare(3, (n, 1)) / 3)
    return stats.t.cdf(x, 3)


def copula_set(n: int = 20_000) -> dict[str, np.ndarray]:
    """name -> 52 parameters followed by the log-normaliser."""
    import pyvinecopulib as pv

    F = pv.BicopFamily
    cases = {"t3-0.7": None}
    for rot in (0, 90, 180, 270):
        cases[f"clayton3-{rot}"] = pv.Bicop(
            family=F.clayton, rotation=rot, parameters=np.array([[3.0]])
        )
        cases[f"gumbel2.5-{rot}"] = pv.Bicop(
            family=F.gumbel, rotation=rot, parameters=np.array([[2.5]])
        )
    cases["clayton8"] = pv.Bicop(family=F.clayton, parameters=np.array([[8.0]]))
    cases["gumbel5"] = pv.Bicop(family=F.gumbel, parameters=np.array([[5.0]]))
    cases["frank8"] = pv.Bicop(family=F.frank, parameters=np.array([[8.0]]))
    cases["frank-15"] = pv.Bicop(family=F.frank, parameters=np.array([[-15.0]]))
    cases["gauss0.8"] = pv.Bicop(family=F.gaussian, parameters=np.array([[0.8]]))
    cases["gauss-0.5"] = pv.Bicop(family=F.gaussian, parameters=np.array([[-0.5]]))
    cases["gauss0.95"] = pv.Bicop(family=F.gaussian, parameters=np.array([[0.95]]))
    cases["bb1-1-1.5"] = pv.Bicop(family=F.bb1, parameters=np.array([[1.0], [1.5]]))
    cases["bb7-1.5-2-90"] = pv.Bicop(family=F.bb7, rotation=90, parameters=np.array([[1.5], [2.0]]))
    cases["joe3"] = pv.Bicop(family=F.joe, parameters=np.array([[3.0]]))
    cases["indep-data"] = pv.Bicop()
    out = {}
    for i, (name, b) in enumerate(cases.items()):
        u = t3_sample(n) if b is None else b.simulate(n, seeds=[100 + i])
        c = av.Bicop.from_data(av.to_pseudo_obs(u))
        out[name] = np.append(c.parameters, c.log_normalizer)
    out["independence"] = np.zeros(53)
    rng = np.random.default_rng(7)
    for k in range(3):
        bc = av.Bicop()
        nl = np.zeros(52)
        # Random natural parameters, shrinking with Hermite degree, plus random atom weights.
        deg = np.array([j + kk for j in range(9) for kk in range(9) if 0 < j + kk <= 8])
        nl[:44] = rng.normal(0.0, 0.4, 44) / deg
        nl[44:] = rng.normal(0.0, 0.5, 8)
        bc = av.Bicop(nl)
        out[f"random{k}"] = np.append(nl, bc.log_normalizer)
    return out


def make(par: np.ndarray) -> av.Bicop:
    return av.Bicop(par[:52], float(par[52]))


def exact_scipy(b: av.Bicop, u: float, v: float, which: int = 1) -> float:
    """Normalised conditional CDF by adaptive quadrature in the running normal score."""

    def g(s):
        r = stats.norm.cdf(s)
        x = np.array([[u, r]]) if which == 1 else np.array([[r, v]])
        return float(b.pdf(x)[0]) * stats.norm.pdf(s)

    run = v if which == 1 else u
    x = stats.norm.ppf(np.clip(run, 1e-300, 1 - 1e-16))
    pts = [-3.5, 3.5]
    kw = dict(limit=400, epsabs=1e-13, epsrel=1e-12)
    den = sum(integrate.quad(g, a, c, **kw)[0] for a, c in [(-40, -3.5), (-3.5, 3.5), (3.5, 40)])
    num = 0.0
    lo = -40.0
    for p in [*pts, x]:
        hi = min(p, x)
        if hi > lo:
            num += integrate.quad(g, lo, hi, **kw)[0]
            lo = hi
    return num / den


def report(names, err1, err2, P) -> None:
    bulk = np.all((P > 0.02) & (P < 0.98), axis=1)
    print(f"{'copula':<16} {'max h1':>9} {'max h2':>9} {'bulk max':>9} {'rms':>9}  worst point")
    worst = (0.0, None)
    for name in names:
        e1, e2 = np.abs(err1[name]), np.abs(err2[name])
        m = max(e1.max(), e2.max())
        i = int(np.argmax(np.maximum(e1, e2)))
        if m > worst[0]:
            worst = (m, name)
        rms = np.sqrt(np.mean(np.concatenate([e1, e2]) ** 2))
        bm = max(e1[bulk].max(), e2[bulk].max())
        print(
            f"{name:<16} {e1.max():9.2e} {e2.max():9.2e} {bm:9.2e} {rms:9.2e}  "
            f"({P[i, 0]:.6g}, {P[i, 1]:.6g}) {'h1' if e1[i] >= e2[i] else 'h2'}"
        )
    print(f"overall max {worst[0]:.3e} ({worst[1]})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    ap.add_argument("--ref")
    ap.add_argument("--scipy", action="store_true")
    ap.add_argument("--timing", action="store_true")
    args = ap.parse_args()
    P = points()
    if args.save:
        cs = copula_set()
        ex = {}
        for name, par in cs.items():
            b = make(par)
            ex[name + "|1"] = b.hfunc1(P, method="exact")
            ex[name + "|2"] = b.hfunc2(P, method="exact")
        np.savez(
            args.save, P=P, names=np.array(list(cs)), **{"par|" + k: v for k, v in cs.items()}, **ex
        )
        args.ref = args.save
    ref = np.load(args.ref)
    names = list(ref["names"])
    P = ref["P"]
    err1, err2 = {}, {}
    for name in names:
        b = make(ref["par|" + name])
        err1[name] = b.hfunc1(P) - ref[name + "|1"]
        err2[name] = b.hfunc2(P) - ref[name + "|2"]
    print(f"atomvine {av.__version__}: tables vs exact on {len(P)} points")
    report(names, err1, err2, P)

    if args.scipy:
        rng = np.random.default_rng(3)
        sub = np.vstack([P[: len(EDGE) ** 2 : 7], P[rng.choice(len(P), 20, replace=False)]])
        worst = 0.0
        for name in names[:: max(1, len(names) // 6)] + ["t3-0.7"]:
            b = make(ref["par|" + name])
            for which in (1, 2):
                ex = (b.hfunc1 if which == 1 else b.hfunc2)(sub, method="exact")
                sp = np.array([exact_scipy(b, u, v, which) for u, v in sub])
                e = np.max(np.abs(ex - sp))
                worst = max(worst, e)
                print(f"exact vs scipy {name:<16} h{which}: max {e:.2e}")
        print(f"exact vs scipy overall max {worst:.2e}")

    if args.timing:
        n = 1_000_000
        U = np.random.default_rng(1).random((n, 2))
        builds, evals = [], []
        for name in names:
            par = ref["par|" + name]
            if not np.any(par[:52]):
                continue
            for _ in range(3):
                b = make(par)
                t0 = time.perf_counter()
                b.hfunc1(U[:1])  # builds both directions
                builds.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            b.hfunc1(U)
            evals.append((time.perf_counter() - t0) / n)
        b = make(ref["par|t3-0.7"])
        b.hfunc1(U[:1])
        t0 = time.perf_counter()
        b.hinv1(U)
        tinv = (time.perf_counter() - t0) / n
        t0 = time.perf_counter()
        b.cdf(U[:100_000])
        tcdf = (time.perf_counter() - t0) / 100_000
        print(
            f"table build median {1e3 * np.median(builds):.2f} ms; hfunc1 eval "
            f"{1e9 * np.median(evals):.0f} ns/pt; hinv1 {1e9 * tinv:.0f} ns/pt; "
            f"cdf (first call builds) {1e9 * tcdf:.0f} ns/pt"
        )
        if hasattr(b._c, "hfunc1_exact"):
            m = 20_000
            t0 = time.perf_counter()
            b.hfunc1(U[:m], method="exact")
            t1 = time.perf_counter()
            b.hfunc1_grad(U[:m])
            t2 = time.perf_counter()
            b.logpdf_grad(U[:m])
            t3 = time.perf_counter()
            print(
                f"exact hfunc1 {1e6 * (t1 - t0) / m:.1f} us/pt; hfunc1_grad "
                f"{1e6 * (t2 - t1) / m:.1f} us/pt; logpdf_grad {1e6 * (t3 - t2) / m:.2f} us/pt"
            )


if __name__ == "__main__":
    main()
