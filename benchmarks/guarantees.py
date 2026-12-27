"""Numerical verification of the statistical guarantees in docs/theory.md.

Every table in docs/theory.md comes from this script. Each experiment is a function; results are
written as JSON lines to benchmarks/results/guarantees/<experiment>.jsonl and summarised by
``--report``.

Usage:
  python benchmarks/guarantees.py run [experiment ...] [--workers 8] [--quick]
  python benchmarks/guarantees.py report

Experiments: certificate, equivariance, edf, wald, se, score, gain, mi_population, mi_coverage.
BLAS and OpenMP are pinned to one thread per worker process.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guarantees_dgp import DGPS, gaussian_feature_means, gaussian_mi  # noqa: E402

import atomvine as av  # noqa: E402
from atomvine import _inference as inf  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "guarantees"
QUICK = os.environ.get("ATOMVINE_GUARANTEES_QUICK") == "1"


def _fit(u, penalty=3.0):
    return av.Bicop.from_data(u, av.FitControlsBicop(penalty=penalty))


# ----------------------------------------------------------------------------- claim 1


def job_certificate(args):
    name, n, penalty, seed = args
    u = av.to_pseudo_obs(DGPS[name].sample(n, seed))
    b = _fit(u, penalty)
    d = b.fit_diagnostics()
    t0 = time.perf_counter()
    r = b.refine()
    return dict(
        name=name,
        n=n,
        penalty=penalty,
        seed=seed,
        converged=d.converged,
        grad_max=d.grad_max,
        status=d.status,
        iters=d.iterations,
        min_eig=d.min_hessian_eigenvalue,
        min_fisher=d.min_fisher_eigenvalue,
        theta_bound=d.theta_error_bound,
        ll_gap_bound=d.loglik_gap_bound,
        refined_converged=r.converged,
        refined_grad=r.grad_max,
        refine_s=time.perf_counter() - t0,
        dtheta_refine=float(np.linalg.norm(b.parameters - _fit(u, penalty).parameters)),
    )


def tasks_certificate():
    names = ["indep", "gauss0.5", "gauss0.95", "clayton3", "clayton10", "x-shape"]
    ns = [50, 200, 1000, 10000, 100000]
    seeds = range(3 if QUICK else 10)
    return [(m, n, p, s) for m in names for n in ns for p in (3.0, 0.0) for s in seeds]


# ----------------------------------------------------------------------------- claim 4 (exact)

_DATA_OPS = {
    "swap": (lambda x: x[:, ::-1], ("swap",)),
    "reflect_u": (lambda x: np.column_stack([1 - x[:, 0], x[:, 1]]), ("reflect_u",)),
    "rot90": (lambda x: np.column_stack([1 - x[:, 1], x[:, 0]]), ("reflect_v", "swap")),
    "rot180": (lambda x: 1 - x, ("reflect_u", "reflect_v")),
}


def job_equivariance(args):
    name, n, seed = args
    u = av.to_pseudo_obs(DGPS[name].sample(n, seed))
    b0 = _fit(u)
    t0 = b0.parameters.copy()
    b0r = _fit(u)
    b0r.refine(tol=1e-13)
    out = []
    for op, (f, chain) in _DATA_OPS.items():
        ut = np.ascontiguousarray(f(u))
        b1 = _fit(ut)
        raw = float(np.abs(b1.parameters - inf.apply_chain(t0, chain)).max())
        b1.refine(tol=1e-13)
        pol = float(np.abs(b1.parameters - inf.apply_chain(b0r.parameters, chain)).max())
        out.append(
            dict(
                name=name,
                n=n,
                seed=seed,
                op=op,
                raw=raw,
                polished=pol,
                scale=float(np.abs(t0).max()),
            )
        )
    return out


def tasks_equivariance():
    return [
        (m, n, s)
        for m in ("clayton3", "three-cluster", "gauss0.5")
        for n in (200, 2000, 20000)
        for s in range(2 if QUICK else 5)
    ]


# ----------------------------------------------------------------------------- claim 2


def job_edf(args):
    """Optimism n (ll_train - ll_test) of the fit, minus the true copula's own train - test gap
    (a control variate with mean ~0 that removes most of the test-set noise)."""
    name, n, seed = args
    dgp = DGPS[name]
    u = av.to_pseudo_obs(dgp.sample(n, seed))
    test = dgp.sample(20000, 10**6 + seed)
    b = _fit(u)
    fit_gap = b.loglik(u) / n - float(np.mean(b.logpdf(test)))
    true_gap = float(np.mean(dgp.logpdf(u)) - np.mean(dgp.logpdf(test)))
    st = b._state
    _, _, cov = inf.model_moments(b.parameters)
    H = cov + np.diag(2 * st.ridge)
    tic = {}
    for margins in ("ranks", "known"):
        psi = inf.rank_corrected_scores(u)[1] if margins == "ranks" else av._core.features(u)
        psi = psi - psi.mean(axis=0)
        tic[margins] = float(np.trace(np.linalg.solve(H, psi.T @ psi / n)))
    return dict(
        name=name,
        n=n,
        seed=seed,
        edf=b.edf,
        optimism=n * (fit_gap - true_gap),
        optimism_raw=n * fit_gap,
        tic_ranks=tic["ranks"],
        tic_known=tic["known"],
    )


def tasks_edf():
    return [
        (m, n, s)
        for m in ("indep", "gauss0.5", "clayton3")
        for n in (200, 1000, 5000)
        for s in range(40 if QUICK else 300)
    ]


# ----------------------------------------------------------------------------- claims 3 and 4


def job_wald(args):
    """Symmetry tests: the full Wald test (14 / 16 constraints, rank-corrected sandwich), the
    moment score test with its chi-square p-value at degree 4 and 8, and the shipped
    parametric-bootstrap version."""
    name, n, seed, boot8 = args
    u = av.to_pseudo_obs(DGPS[name].sample(n, seed))
    b = _fit(u)
    rec = dict(name=name, n=n, seed=seed)
    for test, sym, chain in (
        ("ex", "exchangeability", ("swap",)),
        ("rad", "radial", ("reflect_u", "reflect_v")),
    ):
        rec[f"{test}_wald"] = b.wald_test(inf.symmetry_constraints(chain)).pvalue
        for deg in (4, 8):
            rec[f"{test}_chi2_d{deg}"] = av.symmetry_test(u, sym, deg, n_boot=0).pvalue
        rec[f"{test}_boot_d4"] = av.symmetry_test(u, sym, 4, n_boot=99, seed=seed).pvalue
        if boot8:
            rec[f"{test}_boot_d8"] = av.symmetry_test(u, sym, 8, n_boot=99, seed=seed).pvalue
    return rec


def tasks_wald():
    nulls = ["gauss0.5", "t4-0.5", "x-shape", "clayton2", "gumbel2"]
    alts = ["khoudraji", "three-cluster", "bimodal-diag", "unequal-blobs"]
    r0, r1 = (30, 15) if QUICK else (200, 100)
    t = [
        (m, n, s, m in ("gauss0.5", "x-shape") and n == 500 and s < r1)
        for m in nulls
        for n in (500, 2000)
        for s in range(r0)
    ]
    t += [(m, n, s, False) for m in alts for n in (500, 2000) for s in range(r1)]
    return t


def job_se(args):
    name, n, seed = args
    u = av.to_pseudo_obs(DGPS[name].sample(n, seed))
    b = _fit(u)
    return dict(
        name=name,
        n=n,
        seed=seed,
        theta=b.parameters.tolist(),
        se_ranks=b.standard_errors(margins="ranks").tolist(),
        se_known=b.standard_errors(margins="known").tolist(),
        se_hessian=b.standard_errors(margins="known", estimator="hessian").tolist(),
    )


def tasks_se():
    return [
        (m, n, s)
        for m in ("gauss0.5", "clayton3")
        for n in (500, 5000)
        for s in range(60 if QUICK else 400)
    ]


# ----------------------------------------------------------------------------- claim 5


def _grid_score(u, max_degree):
    """The score statistic with grid moments m0, Sigma0 instead of permutation moments."""
    g = inf.grid()
    sel = (g.ij >= 1) & (g.ik >= 1) & (g.ij + g.ik <= max_degree)
    sel = np.concatenate([sel, np.zeros(8, bool)])
    _, m0, s0 = inf._independence_moments()
    d = av._core.features(np.ascontiguousarray(u))[:, sel].mean(axis=0) - m0[sel]
    stat = u.shape[0] * d @ np.linalg.solve(s0[np.ix_(sel, sel)], d)
    return inf.chi2_sf(stat, int(sel.sum()))


def job_score(args):
    name, n, seed, perms = args
    x = DGPS[name].sample(n, seed)
    u = av.to_pseudo_obs(x)
    rec = dict(name=name, n=n, seed=seed)
    for deg in (4, 6, 8):
        rec[f"chi2_d{deg}"] = av.independence_test(u, max_degree=deg).pvalue
    rec["grid_d4"] = _grid_score(u, 4)
    rec["grid_d8"] = _grid_score(u, 8)
    if perms:
        rec["perm_d8"] = av.independence_test(
            u, max_degree=8, n_permutations=perms, seed=seed
        ).pvalue
    rec["kendall"] = float(stats.kendalltau(u[:, 0], u[:, 1]).pvalue)
    rec["spearman"] = float(stats.spearmanr(u[:, 0], u[:, 1]).pvalue)
    return rec


def tasks_score():
    reps = 400 if QUICK else 2000
    t = [
        ("indep", n, s, 199 if s < reps // 4 else 0)
        for n in (200, 1000, 10000)
        for s in range(reps if n < 10000 else reps // 2)
    ]
    alts = [
        "gauss0.15",
        "clayton0.3",
        "x-shape-weak",
        "t3-0",
        "three-cluster-weak",
        "scale-mix",
        "bimodal-diag",
    ]
    t += [
        (m, n, s, 199 if s < 100 else 0)
        for m in alts
        for n in (100, 300)
        for s in range(100 if QUICK else 500)
    ]
    return t


def job_gain(args):
    rho, n, seed = args
    dgp = DGPS[f"gauss{rho}"]
    u = av.to_pseudo_obs(dgp.sample(n, seed))
    b = _fit(u)
    st = b._state
    obj = av._core.PairCopula.log_partition(b.parameters.tolist())
    pen = float(np.sum(st.ridge * b.parameters**2))
    a0, _, _ = inf._independence_moments()
    actual = n * (a0 - (b.log_normalizer - b.parameters @ st.mhat + pen))
    return dict(
        rho=rho,
        n=n,
        seed=seed,
        one_step=av.independence_test(u).loglik_gain,
        actual=float(actual),
        loglik=float(b.loglik(u)),
        _A=obj,
    )


def tasks_gain():
    return [
        (r, n, s)
        for r in ("0", "0.05", "0.1", "0.2", "0.4", "0.7")
        for n in (500, 5000)
        for s in range(10 if QUICK else 50)
    ]


# ----------------------------------------------------------------------------- claim 6


def job_mi_population(args):
    name, n, seed = args
    dgp = DGPS[name]
    u = av.to_pseudo_obs(dgp.sample(n, seed))
    b = _fit(u, 0.0)
    b.refine()
    diag = b.fit_diagnostics()
    th = b.parameters
    fs, ts, ls = [], [], []
    for c in range(10 if not QUICK else 2):  # 2e6 draws in chunks of 2e5
        big, lc = dgp.sample_with_logpdf(200_000, 7 * 10**6 + 100 * seed + c)
        f = av._core.features(np.ascontiguousarray(big))
        fs.append(f.sum(axis=0))
        ts.append(f @ th)
        ls.append(lc)
    terms, lc = np.concatenate(ts), np.concatenate(ls)
    ef = np.sum(fs, axis=0) / len(terms)
    a_exact = inf.exact_log_partition(th)
    a_exact_fine = inf.exact_log_partition(th, nodes=320)
    a_grid = av._core.PairCopula.log_partition(th.tolist())
    if name.startswith("gauss"):  # exact: closed-form I, E_c[phi] by quadrature
        ef = gaussian_feature_means(dgp, av._core.features)
        terms = np.zeros(2)
    mi = gaussian_mi(dgp) if name.startswith("gauss") else float(np.mean(lc))
    mi_se = 0.0 if name.startswith("gauss") else float(np.std(lc) / np.sqrt(len(lc)))
    return dict(
        name=name,
        n=n,
        seed=seed,
        mi=mi,
        mi_se=mi_se,
        bound=float(th @ ef - a_exact),
        bound_se=float(np.std(terms) / np.sqrt(len(terms))),
        bound_grid=float(th @ ef - a_grid),
        a_grid_minus_exact=a_grid - a_exact,
        quad_conv=a_exact_fine - a_exact,
        converged=diag.converged,
    )


def tasks_mi_population():
    names = [
        "gauss0.3",
        "gauss0.7",
        "gauss0.9",
        "clayton3",
        "x-shape",
        "bimodal-diag",
        "anti-clusters",
        "three-cluster",
        "scale-mix",
        "unequal-blobs",
    ]
    return [(m, 50_000 if QUICK else 200_000, s) for m in names for s in range(2)]


def job_mi_coverage(args):
    name, n, seed = args
    dgp = DGPS[name]
    u = av.to_pseudo_obs(dgp.sample(n, seed))
    b = _fit(u)
    r = b.mi_lower_bound(level=0.9)
    return dict(
        name=name,
        n=n,
        seed=seed,
        est=r.estimate,
        lower=r.lower,
        upper=r.upper,
        insample=b.loglik(u) / n + b.log_normalizer - inf.exact_log_partition(b.parameters),
    )


def tasks_mi_coverage():
    return [
        (m, n, s)
        for m in ("gauss0.5", "clayton3", "x-shape", "indep")
        for n in (500, 5000)
        for s in range(50 if QUICK else 200)
    ]


EXPERIMENTS = {
    "certificate": (job_certificate, tasks_certificate),
    "equivariance": (job_equivariance, tasks_equivariance),
    "edf": (job_edf, tasks_edf),
    "wald": (job_wald, tasks_wald),
    "se": (job_se, tasks_se),
    "score": (job_score, tasks_score),
    "gain": (job_gain, tasks_gain),
    "mi_population": (job_mi_population, tasks_mi_population),
    "mi_coverage": (job_mi_coverage, tasks_mi_coverage),
}


def run(names, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        job, tasks = EXPERIMENTS[name]
        t = tasks()
        t0 = time.perf_counter()
        with ProcessPoolExecutor(workers) as ex, open(OUT / f"{name}.jsonl", "w") as f:
            for res in ex.map(job, t, chunksize=max(1, len(t) // (8 * workers))):
                for r in res if isinstance(res, list) else [res]:
                    f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(t)} tasks in {time.perf_counter() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------- report


def _load(name):
    with open(OUT / f"{name}.jsonl") as f:
        return [json.loads(x) for x in f if x.strip()]


def _rej(p, a=0.05):
    p = np.asarray([x for x in p if x is not None], float)
    return float(np.mean(p < a)), len(p)


def report():
    lines = []
    P = lines.append
    if (OUT / "certificate.jsonl").exists():
        R = _load("certificate")
        P(
            "## certificate\n| n | penalty | converged | median grad | max grad | max theta bound "
            "| max loglik-gap bound | refined converged | min Hessian eig (min) |"
        )
        P("|---|---|---|---|---|---|---|---|---|")
        for n, pen in itertools.product(sorted({r["n"] for r in R}), (3.0, 0.0)):
            g = [r for r in R if r["n"] == n and r["penalty"] == pen]
            gm = np.array([r["grad_max"] for r in g])
            P(
                f"| {n} | {pen:g} | {np.mean([r['converged'] for r in g]):.0%} | {np.median(gm):.1e} "
                f"| {gm.max():.1e} | {max(r['theta_bound'] for r in g):.1e} "
                f"| {max(r['ll_gap_bound'] for r in g):.1e} "
                f"| {np.mean([r['refined_converged'] for r in g]):.0%} "
                f"| {min(r['min_eig'] for r in g):.1e} |"
            )
        st = {}
        for r in R:
            st.setdefault((r["penalty"], r["status"]), 0)
            st[(r["penalty"], r["status"])] += 1
        P(
            "\nstatus counts: "
            + "; ".join(f"penalty {k[0]:g}, {k[1]}: {v}" for k, v in sorted(st.items()))
        )
    if (OUT / "equivariance.jsonl").exists():
        R = _load("equivariance")
        P(
            "\n## equivariance (max |theta(T data) - T theta(data)|, relative to max |theta|)\n"
            "| op | n | default fit (max) | refined to 1e-13 (max) |\n|---|---|---|---|"
        )
        for op in _DATA_OPS:
            for n in sorted({r["n"] for r in R}):
                g = [r for r in R if r["op"] == op and r["n"] == n]
                P(
                    f"| {op} | {n} | {max(r['raw'] / r['scale'] for r in g):.1e} "
                    f"| {max(r['polished'] / r['scale'] for r in g):.1e} |"
                )
    if (OUT / "edf.jsonl").exists():
        R = _load("edf")
        P(
            "\n## edf vs optimism n (ll_train - ll_test), control variate: the true copula's gap\n"
            "| copula | n | mean edf | mean TIC (ranks) | mean TIC (known) | mean optimism (+- 2 se) | nominal |\n"
            "|---|---|---|---|---|---|---|"
        )
        for m in dict.fromkeys(r["name"] for r in R):
            for n in sorted({r["n"] for r in R}):
                g = [r for r in R if r["name"] == m and r["n"] == n]
                o = np.array([r["optimism"] for r in g])
                P(
                    f"| {m} | {n} | {np.mean([r['edf'] for r in g]):.1f} | "
                    f"{np.mean([r['tic_ranks'] for r in g]):.1f} | "
                    f"{np.mean([r['tic_known'] for r in g]):.1f} | {o.mean():.1f} +- "
                    f"{2 * o.std() / np.sqrt(len(o)):.1f} | 52 |"
                )
    if (OUT / "wald.jsonl").exists():
        R = _load("wald")
        keys = ["wald", "chi2_d4", "chi2_d8", "boot_d4", "boot_d8"]
        for test in ("ex", "rad"):
            P(
                f"\n## symmetry tests ({test}): rejection rate at 5% (reps)\n| copula | n | "
                + " | ".join(keys)
                + " |\n|---|---|"
                + "---|" * len(keys)
            )
            for m in dict.fromkeys(r["name"] for r in R):
                for n in sorted({r["n"] for r in R}):
                    g = [r for r in R if r["name"] == m and r["n"] == n]
                    cells = []
                    for k in keys:
                        rate, cnt = _rej([r.get(f"{test}_{k}") for r in g])
                        cells.append(f"{rate:.3f} ({cnt})" if cnt else "")
                    P(f"| {m} | {n} | " + " | ".join(cells) + " |")
    if (OUT / "se.jsonl").exists():
        R = _load("se")
        P(
            "\n## standard errors: mean estimated SE / Monte Carlo SD of theta_hat, median over the "
            "dependence parameters (j, k >= 1) and atoms\n| copula | n | ranks | known | hessian |"
            "\n|---|---|---|---|---|"
        )
        g0 = inf.grid()
        dep = np.concatenate([(g0.ij >= 1) & (g0.ik >= 1), np.ones(8, bool)])
        for m in dict.fromkeys(r["name"] for r in R):
            for n in sorted({r["n"] for r in R}):
                g = [r for r in R if r["name"] == m and r["n"] == n]
                sd = np.array([r["theta"] for r in g]).std(axis=0)[dep]
                cells = []
                for k in ("se_ranks", "se_known", "se_hessian"):
                    ratio = np.array([r[k] for r in g]).mean(axis=0)[dep] / sd
                    cells.append(
                        f"{np.median(ratio):.2f} [{np.quantile(ratio, 0.1):.2f}, "
                        f"{np.quantile(ratio, 0.9):.2f}]"
                    )
                P(f"| {m} | {n} | " + " | ".join(cells) + " |")
    if (OUT / "score.jsonl").exists():
        R = _load("score")
        keys = [
            "chi2_d4",
            "chi2_d6",
            "chi2_d8",
            "perm_d8",
            "grid_d4",
            "grid_d8",
            "kendall",
            "spearman",
        ]
        P(
            "\n## score test: rejection rate at 5% (reps)\n| copula | n | "
            + " | ".join(keys)
            + " |\n|---|---|"
            + "---|" * len(keys)
        )
        for m in dict.fromkeys(r["name"] for r in R):
            for n in sorted({r["n"] for r in R if r["name"] == m}):
                g = [r for r in R if r["name"] == m and r["n"] == n]
                cells = []
                for k in keys:
                    rate, cnt = _rej([r.get(k) for r in g])
                    cells.append(f"{rate:.3f} ({cnt})")
                P(f"| {m} | {n} | " + " | ".join(cells) + " |")
        g = [r for r in R if r["name"] == "indep"]
        for n in sorted({r["n"] for r in g}):
            for k in ("chi2_d4", "chi2_d8"):
                p = np.array([r[k] for r in g if r["n"] == n])
                P(
                    f"indep n={n} {k}: size at 1% {np.mean(p < 0.01):.4f}, 10% {np.mean(p < 0.1):.4f}, "
                    f"KS vs uniform p = {stats.kstest(p, 'uniform').pvalue:.2g}"
                )
    if (OUT / "gain.jsonl").exists():
        R = _load("gain")
        P(
            "\n## one-step loglik gain vs fitted penalised gain (Gaussian rho)\n| rho | n | one-step "
            "| actual | ratio |\n|---|---|---|---|---|"
        )
        for rho in dict.fromkeys(r["rho"] for r in R):
            for n in sorted({r["n"] for r in R}):
                g = [r for r in R if r["rho"] == rho and r["n"] == n]
                a = np.mean([r["one_step"] for r in g])
                b = np.mean([r["actual"] for r in g])
                P(f"| {rho} | {n} | {a:.1f} | {b:.1f} | {a / b:.2f} |")
    if (OUT / "mi_population.jsonl").exists():
        R = _load("mi_population")
        P(
            "\n## MI population check (penalty 0, refined; E_c[phi] from 2e6 draws)\n| copula | n | "
            "I (MC se) | DV bound (se) | I - bound | grid-A bound | A_grid - A_exact | quad conv "
            "| converged |\n|---|---|---|---|---|---|---|---|---|"
        )
        for r in R:
            P(
                f"| {r['name']} | {r['n']} | {r['mi']:.4f} ({r['mi_se']:.4f}) | {r['bound']:.4f} "
                f"({r['bound_se']:.4f}) | {r['mi'] - r['bound']:.4f} | {r['bound_grid']:.4f} | "
                f"{r['a_grid_minus_exact']:.1e} | {r['quad_conv']:.0e} | {r['converged']} |"
            )
    if (OUT / "mi_coverage.jsonl").exists():
        R = _load("mi_coverage")
        truth = {}
        for m in dict.fromkeys(r["name"] for r in R):
            dgp = DGPS[m]
            if m.startswith("gauss"):
                truth[m] = gaussian_mi(dgp)
            elif m == "indep":
                truth[m] = 0.0
            else:
                truth[m] = float(np.mean(dgp.sample_with_logpdf(2_000_000, 99)[1]))
        P(
            "\n## MI lower bound, cross-fitted (level 0.9 two-sided -> 95% one-sided)\n| copula | n | "
            "I | mean estimate | P(lower <= I) | mean in-sample plug-in |\n|---|---|---|---|---|---|"
        )
        for m in truth:
            for n in sorted({r["n"] for r in R}):
                g = [r for r in R if r["name"] == m and r["n"] == n]
                P(
                    f"| {m} | {n} | {truth[m]:.4f} | {np.mean([r['est'] for r in g]):.4f} | "
                    f"{np.mean([r['lower'] <= truth[m] for r in g]):.3f} | "
                    f"{np.mean([r['insample'] for r in g]):.4f} |"
                )
    text = "\n".join(lines)
    (OUT / "report.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("experiments", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:  # read by the worker processes too
        os.environ["ATOMVINE_GUARANTEES_QUICK"] = "1"
        QUICK = True
    if a.cmd == "run":
        run(a.experiments or list(EXPERIMENTS), a.workers)
    else:
        report()
