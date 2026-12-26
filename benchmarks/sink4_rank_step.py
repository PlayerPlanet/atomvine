"""Does sink4 need its rank step inside a vine? (issue #14)

The sink4 fit ranks each column before binning, because its profiled objective is the
likelihood only when the binned data have exactly uniform margins. In a vine, trees above the
first are fitted to h-function outputs F(x | D), which are only approximately uniform. Three
ways to feed them to sink4 are compared on a fixed D-vine (all edges sink4, automatic
penalty), on held-out data:

  rerank      h-outputs are re-ranked to rank / (n + 1) before the next tree, and the next
              tree's h-functions are evaluated at those ranks. This is what Vinecop does for
              both families (the ATOMS8 vine always worked this way); sink4's rank step is then
              the identity.
  raw-ranked  raw h-outputs are propagated (h of h of ...), and sink4's rank step ranks them
              inside each fit.
  raw-norank  raw h-outputs are propagated and binned as they are (rank step off,
              Sink4FitSettings.rank = False, which is not exposed in the Python API).

Also recorded: how far the raw h-outputs are from uniform (Kolmogorov-Smirnov distance) and the
Newton diagnostics of the fits (iterations hitting the cap of 60, the final gradient norm).
"rerank" must agree with Vinecop.from_data(..., family_set=("sink4",), matrix=D-vine) to
rounding, which the script checks.

The data are copulas of 5-dimensional three-component Gaussian mixtures (multimodal in every
pair and not a simplified vine, so every tree carries signal).

Usage:
  python benchmarks/sink4_rank_step.py --out benchmarks/results/sink4_rank_step.jsonl
  python benchmarks/sink4_rank_step.py --report benchmarks/results/sink4_rank_step.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
from scipy import stats

import atomvine as av
from atomvine import _core

warnings.simplefilter("ignore", FutureWarning)  # ExperimentalWarning
from atomvine.experimental import FitControlsSink4  # noqa: E402

D = 5


def mixture_copula_sample(n: int, seed: int, model_seed: int) -> np.ndarray:
    """Pseudo-observation-free sample: the exact copula scale of a Gaussian mixture."""
    mr = np.random.default_rng(model_seed)
    K = 3
    mu = mr.normal(0.0, 1.6, (K, D))
    covs = []
    for _ in range(K):
        A = mr.normal(size=(D, D))
        S = A @ A.T + 0.5 * np.eye(D)
        s = np.sqrt(np.diag(S))
        covs.append(S / np.outer(s, s))
    w = np.full(K, 1.0 / K)
    rng = np.random.default_rng(seed)
    k = rng.choice(K, size=n, p=w)
    x = np.empty((n, D))
    for c in range(K):
        idx = k == c
        x[idx] = rng.multivariate_normal(mu[c], covs[c], size=idx.sum())
    # margins of the mixture: F_j(x) = sum_c w_c Phi((x - mu_cj) / 1)
    u = np.zeros_like(x)
    for c in range(K):
        u += w[c] * stats.norm.cdf(x - mu[c][None, :])
    return np.clip(u, 1e-12, 1 - 1e-12)


def rank01(x: np.ndarray) -> np.ndarray:
    return av.to_pseudo_obs(x).ravel()


def fit_dvine(u: np.ndarray, variant: str):
    """Fit a D-vine (order 0..D-1) with sink4 edges; returns the copulas and fit diagnostics."""
    s = FitControlsSink4()._to_core()
    s.rank = variant != "raw-norank"
    L = [u[:, i] for i in range(D - 1)]
    R = [u[:, i + 1] for i in range(D - 1)]
    trees, diag = [], []
    for t in range(1, D):
        cops, info = [], []
        for i in range(D - t):
            X = np.ascontiguousarray(np.column_stack([L[i], R[i]]))
            c = _core.Sink4Copula.fit(X, s)
            cops.append(c)
            info.append(
                {
                    "tree": t,
                    "iterations": c.iterations,
                    "grad_inf": c.grad_inf,
                    "penalty": [c.lam, c.q],
                    "edf": c.edf,
                    # largest KS distance of the two inputs from U(0, 1)
                    "ks": max(
                        stats.kstest(L[i], "uniform").statistic,
                        stats.kstest(R[i], "uniform").statistic,
                    ),
                    "range": [
                        float(min(L[i].min(), R[i].min())),
                        float(max(L[i].max(), R[i].max())),
                    ],
                }
            )
        trees.append(cops)
        diag += info
        if t == D - 1:
            break
        nL, nR = [], []
        for i in range(D - t - 1):
            X = np.ascontiguousarray(np.column_stack([L[i], R[i]]))
            Y = np.ascontiguousarray(np.column_stack([L[i + 1], R[i + 1]]))
            hl = np.asarray(cops[i].hfunc2(X))  # F(x_i | x_{i+1..i+t})
            hr = np.asarray(cops[i + 1].hfunc1(Y))  # F(x_{i+t+1} | x_{i+1..i+t})
            if variant == "rerank":
                hl, hr = rank01(hl), rank01(hr)
            nL.append(hl)
            nR.append(hr)
        L, R = nL, nR
    return trees, diag


def dvine_logpdf(trees, u: np.ndarray) -> np.ndarray:
    """Log-density of the D-vine at u, propagating raw h-values (as Vinecop.logpdf does)."""
    out = np.zeros(u.shape[0])
    L = [u[:, i] for i in range(D - 1)]
    R = [u[:, i + 1] for i in range(D - 1)]
    for t, cops in enumerate(trees, start=1):
        Xs = [np.ascontiguousarray(np.column_stack([L[i], R[i]])) for i in range(D - t)]
        for i, c in enumerate(cops):
            out += np.asarray(c.logpdf(Xs[i]))
        if t == D - 1:
            break
        L = [np.asarray(cops[i].hfunc2(Xs[i])) for i in range(D - t - 1)]
        R = [np.asarray(cops[i + 1].hfunc1(Xs[i + 1])) for i in range(D - t - 1)]
    return out


def dvine_matrix() -> np.ndarray:
    M = np.zeros((D, D), dtype=int)
    # vinecopulib D-vine on the order 1..D
    for e in range(D - 1):
        M[D - 1 - e, e] = e + 1
        for t in range(D - 1 - e):
            M[t, e] = e + 2 + t
    M[0, D - 1] = D
    return M


def run(out: str, quick: bool) -> None:
    ns = [2_000, 10_000] if quick else [2_000, 10_000, 50_000]
    models = range(3)
    seeds = range(2 if quick else 3)
    M = dvine_matrix()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        for model in models:
            ut = mixture_copula_sample(50_000, 999, model)
            for n in ns:
                for seed in seeds:
                    u = av.to_pseudo_obs(mixture_copula_sample(n, seed, model))
                    res = {}
                    for variant in ("rerank", "raw-ranked", "raw-norank"):
                        t0 = time.perf_counter()
                        trees, diag = fit_dvine(u, variant)
                        secs = time.perf_counter() - t0
                        ll = dvine_logpdf(trees, ut)
                        res[variant] = ll
                        hi = [x for x in diag if x["tree"] > 1]
                        rec = {
                            "model": model,
                            "n": n,
                            "seed": seed,
                            "variant": variant,
                            "test_ll": float(np.mean(ll)),
                            "fit_s": secs,
                            "ks_max_tree2plus": max(x["ks"] for x in hi),
                            "capped_fits": sum(x["iterations"] >= 60 for x in diag),
                            "max_grad_inf": max(x["grad_inf"] for x in diag),
                            "penalties_tree2plus": [x["penalty"] for x in hi],
                        }
                        f.write(json.dumps(rec) + "\n")
                        print(rec, flush=True)
                    # The integrated vine must reproduce "rerank".
                    v = av.Vinecop.from_data(
                        u,
                        controls=av.FitControlsVinecop(
                            family_set=("sink4",), selection_criterion="loglik", num_threads=1
                        ),
                        matrix=M,
                    )
                    gap = float(np.max(np.abs(v.logpdf(ut) - res["rerank"])))
                    f.write(
                        json.dumps(
                            {
                                "model": model,
                                "n": n,
                                "seed": seed,
                                "check_vinecop_vs_rerank_max_abs": gap,
                            }
                        )
                        + "\n"
                    )
                    print("Vinecop vs rerank max |dlogpdf|:", gap, flush=True)


def report(path: str) -> None:
    recs = [json.loads(line) for line in open(path) if line.strip()]
    checks = [r for r in recs if "check_vinecop_vs_rerank_max_abs" in r]
    recs = [r for r in recs if "variant" in r]
    print("Held-out mean log-likelihood per observation (5-d Gaussian-mixture copulas, D-vine,")
    print("all edges sink4), averaged over seeds; difference to 'rerank' in mnats (+ = better).")
    print(
        f"{'model':>5} {'n':>7} {'rerank':>8} {'raw-ranked':>16} {'raw-norank':>16}"
        f" {'KS(h) tree2+':>13} {'capped fits':>12}"
    )
    keys = sorted({(r["model"], r["n"]) for r in recs})
    for model, n in keys:
        row = {}
        for var in ("rerank", "raw-ranked", "raw-norank"):
            rs = [r for r in recs if r["model"] == model and r["n"] == n and r["variant"] == var]
            row[var] = (np.mean([r["test_ll"] for r in rs]), rs)
        base = row["rerank"][0]
        ks = np.mean([r["ks_max_tree2plus"] for r in row["raw-ranked"][1]])
        capped = "/".join(
            str(sum(r["capped_fits"] for r in row[v][1]))
            for v in ("rerank", "raw-ranked", "raw-norank")
        )
        print(
            f"{model:>5} {n:>7} {base:8.4f} "
            f"{row['raw-ranked'][0]:8.4f} ({1e3 * (row['raw-ranked'][0] - base):+5.1f}) "
            f"{row['raw-norank'][0]:8.4f} ({1e3 * (row['raw-norank'][0] - base):+5.1f}) "
            f"{ks:13.4f} {capped:>12}"
        )
    if checks:
        print(
            f"\nVinecop(family_set=('sink4',), matrix=D-vine) vs 'rerank': max |dlogpdf| = "
            f"{max(c['check_vinecop_vs_rerank_max_abs'] for c in checks):.2e}"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--report")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(a.report)
    else:
        run(a.out or "benchmarks/results/sink4_rank_step.jsonl", a.quick)
