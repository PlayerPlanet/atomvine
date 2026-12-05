"""Fit a vine to stock-like returns with tail dependence and compare it with pyvinecopulib.

Run with:  python examples/quickstart.py
"""

import time

import numpy as np

import atomvine as av

rng = np.random.default_rng(0)
n, d = 20_000, 6

# A Student-t factor model: common heavy-tailed shocks give tail dependence between all margins.
factor = rng.standard_t(4, size=(n, 1))
x = 0.7 * factor + 0.5 * rng.standard_t(4, size=(n, d))
u = av.to_pseudo_obs(x)
train, test = u[: n // 2], u[n // 2 :]

t0 = time.perf_counter()
vine = av.Vinecop.from_data(train)
secs = time.perf_counter() - t0
print(f"atomvine   fit {secs:6.2f} s   test loglik/n {vine.loglik(test) / len(test):.4f}")
print(vine)
print("R-vine matrix:\n", vine.matrix)

try:
    import pyvinecopulib as pv
except ImportError:
    print("pip install pyvinecopulib to compare")
else:
    for name, fams in [("tll", [pv.BicopFamily.tll]), ("parametric", pv.parametric)]:
        t0 = time.perf_counter()
        m = pv.Vinecop.from_data(train, controls=pv.FitControlsVinecop(family_set=fams))
        secs = time.perf_counter() - t0
        print(f"pv {name:<10} fit {secs:6.2f} s   test loglik/n {m.loglik(test) / len(test):.4f}")

# Simulate from the fitted vine; tail dependence survives.
s = vine.simulate(n, seeds=[1])
q = 0.05
emp = np.mean((u[:, 0] < q) & (u[:, 1] < q)) / q
sim = np.mean((s[:, 0] < q) & (s[:, 1] < q)) / q
print(f"P(U2 < {q} | U1 < {q}): data {emp:.3f}, simulated {sim:.3f}")
