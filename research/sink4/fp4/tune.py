"""Choose the default penalty of sink4 and the rule of fit_auto.

    python -m research.fp4.tune grid         -> results/tune_grid.csv
    python -m research.fp4.tune candidates   -> results/tune_candidates.csv

grid: mean KL over the nine tuning copulas of benchmarks/tune_penalty.py for (Ke, lambda, q),
the protocol that chose ATOMS8's default. candidates: the penalty candidates of
sink4.fit_auto on those nine copulas and two tuning mixtures, with the KL of the AIC choice.
None of the tuning copulas is a benchmark case.
"""

from __future__ import annotations

import csv
import itertools
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import atomvine as av

from . import cases, sink4

OUT = Path(__file__).resolve().parent / "results"
NS = [1000, 10_000]
GRID = [
    (Ke, lam, q, True)
    for Ke in (8, 12, 16)
    for lam in (1.0, 3.0, 10.0, 30.0)
    for q in (2.0, 3.0, 4.0)
] + [(12, lam, 3.0, False) for lam in (3.0, 10.0)]
N_TEST = 50_000


def _data(name, n, seed):
    truth = cases.tuning_cases()[name]
    ut, lt = truth.sample_with_truth(N_TEST, 77_777)
    up = av.to_pseudo_obs(truth.sample_with_truth(n, 50_000 + seed)[0])
    return up, ut, lt


def _grid_job(job):
    warnings.simplefilter("ignore")
    name, n, seed = job
    up, ut, lt = _data(name, n, seed)
    rows = []
    for Ke, lam, q, atoms in GRID:
        f = sink4.fit_data(up, sink4.basis(Ke=Ke), lam=lam, q=q, atoms=atoms)
        kl = float(np.mean(lt - f.copula.logpdf(ut)))
        rows.append(dict(case=name, n=n, seed=seed, Ke=Ke, lam=lam, q=q, atoms=atoms, kl=kl,
                         edf=f.edf, it=f.iterations))  # fmt: skip
    return rows


def _cand_job(job):
    warnings.simplefilter("ignore")
    name, n, seed, Ke = job
    up, ut, lt = _data(name, n, seed)
    bs = sink4.basis(Ke=Ke)
    N = bs.grid.counts(up)
    rows = []
    for lam, q in sink4.CANDIDATES:
        f = sink4.fit(N, bs, lam=lam, q=q)
        kl = float(np.mean(lt - f.copula.logpdf(ut)))
        rows.append(dict(case=name, n=n, seed=seed, Ke=Ke, lam=lam, q=q, kl=kl, edf=f.edf,
                         mean_loglik=f.mean_loglik, it=f.iterations))  # fmt: skip
    b = av.Bicop.from_data(np.ascontiguousarray(up))
    kl = float(np.mean(lt - b.logpdf(np.ascontiguousarray(ut))))
    rows.append(dict(case=name, n=n, seed=seed, Ke=0, lam=3.0, q=3.0, kl=kl, edf=b.edf,
                     mean_loglik=float("nan"), it=0))  # fmt: skip
    return rows


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def grid(seeds=2, procs=8):
    jobs = list(itertools.product(cases.TRUTHS, NS, range(seeds)))
    with Pool(procs) as pool:
        rows = [r for rs in pool.map(_grid_job, jobs) for r in rs]
    _write(OUT / "tune_grid.csv", rows)


def candidates(seeds=3, procs=8):
    jobs = list(itertools.product(cases.tuning_cases(), NS, range(seeds), (12, 16)))
    with Pool(procs) as pool:
        rows = [r for rs in pool.map(_cand_job, jobs) for r in rs]
    _write(OUT / "tune_candidates.csv", rows)
    smooth = set(cases.TRUTHS)
    print("mean KL (milli-nats): nine smooth tuning copulas | two tuning mixtures")
    print("                    " + "".join(f"  n={n:<6d}" for n in NS) * 2)

    def cell(sel, group, n):
        v = [r["kl"] for r in rows if sel(r) and (r["case"] in smooth) == group and r["n"] == n]
        return f"{np.mean(v) * 1e3:9.2f}"

    print("atoms8              " + "".join(cell(lambda r: r["Ke"] == 0, g, n)
                                             for g in (True, False) for n in NS))  # fmt: skip
    for Ke in (12, 16):
        for lam, q in sink4.CANDIDATES:
            sel = lambda r, Ke=Ke, lam=lam, q=q: (r["Ke"], r["lam"], r["q"]) == (Ke, lam, q)  # noqa: E731
            print(f"Ke={Ke} lam={lam:3.1f} q={q:1.0f}  " + "".join(
                cell(sel, g, n) for g in (True, False) for n in NS))  # fmt: skip
        for c in (1.0, 1.5, 2.0, 3.0):
            line = f"Ke={Ke} AIC x {c:3.1f}     "
            for g in (True, False):
                for n in NS:
                    v = []
                    keys = {(r["case"], r["seed"]) for r in rows
                            if (r["case"] in smooth) == g and r["n"] == n}  # fmt: skip
                    for k in keys:
                        rs = [r for r in rows if (r["case"], r["seed"]) == k and r["n"] == n
                              and r["Ke"] == Ke]  # fmt: skip
                        v.append(max(rs, key=lambda r: n * r["mean_loglik"] - c * r["edf"])["kl"])
                    line += f"{np.mean(v) * 1e3:9.2f}"
            print(line)


if __name__ == "__main__":
    {"grid": grid, "candidates": candidates}[sys.argv[1] if len(sys.argv) > 1 else "candidates"]()
