"""Choose the default small-sample penalty of the ATOMS8 fit.

For each true pair copula, sample size and penalty setting (lambda, q), fit on
pseudo-observations and measure the KL divergence to the truth on a large held-out sample.

The tuning copulas use different parameters from the benchmark cases in run.py, and different
random seeds, so the default is not fitted to the benchmark.

    python benchmarks/tune_penalty.py --out benchmarks/out/tune.jsonl
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy as np
import pyvinecopulib as pv

import atomvine as av

F = pv.BicopFamily
TRUTHS = {
    "independence": lambda: pv.Bicop(),
    "gaussian-0.3": lambda: pv.Bicop(family=F.gaussian, parameters=np.array([[0.3]])),
    "gaussian-0.8": lambda: pv.Bicop(family=F.gaussian, parameters=np.array([[0.8]])),
    "student-(-0.4,6)": lambda: pv.Bicop(family=F.student, parameters=np.array([[-0.4], [6.0]])),
    "clayton-1.5": lambda: pv.Bicop(family=F.clayton, parameters=np.array([[1.5]])),
    "gumbel-1.6-r180": lambda: pv.Bicop(
        family=F.gumbel, rotation=180, parameters=np.array([[1.6]])
    ),
    "frank-4": lambda: pv.Bicop(family=F.frank, parameters=np.array([[4.0]])),
    "joe-1.8-r90": lambda: pv.Bicop(family=F.joe, rotation=90, parameters=np.array([[1.8]])),
    "bb8-(3,0.8)": lambda: pv.Bicop(family=F.bb8, parameters=np.array([[3.0], [0.8]])),
}
NS = [300, 1000, 3000, 10_000, 100_000]
GRID = [(0.0, 0.0)] + [(lam, q) for lam in (1.0, 2.0, 3.0, 5.0, 10.0) for q in (1.0, 2.0, 3.0)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("benchmarks/out/tune.jsonl"))
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    kl = collections.defaultdict(list)
    with a.out.open("w") as f:
        for name, make in TRUTHS.items():
            truth = make()
            ut = truth.sample(50_000, seeds=[77_777])
            lt = np.log(truth.pdf(ut))
            for n, seed in itertools.product(NS, range(a.seeds)):
                up = av.to_pseudo_obs(truth.sample(n, seeds=[50_000 + seed]))
                for lam, q in GRID:
                    o = av._core.FitOptions()
                    o.penalty, o.penalty_power = lam, q
                    pc = av._core.PairCopula.fit(up, o)
                    v = float(np.mean(lt - pc.logpdf(ut)))
                    kl[(lam, q, n)].append(v)
                    row = dict(case=name, n=n, seed=seed, lam=lam, q=q, kl=v, it=pc.iterations)
                    f.write(json.dumps(row) + "\n")
    print("mean KL over copulas (milli-nats)")
    print("lambda  q   " + "".join(f"{n:>9}" for n in NS))
    for lam, q in GRID:
        cells = "".join(f"{np.mean(kl[(lam, q, n)]) * 1e3:9.2f}" for n in NS)
        print(f"{lam:6.1f} {q:3.0f}   " + cells)


if __name__ == "__main__":
    main()
