#!/usr/bin/env python3
"""Where does the atom data pass spend its time? Compare the per-atom loop against a
compiled/chunked variant on the shapes level 0 uses at d=100, n=100k."""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/tmp/boats/bc9183750/tmp/opencode/proto")
import level01 as L  # noqa: E402

dev = torch.device("cuda")
model = L.Model()
n, d, C = 100_000, 100, 128
rng = np.random.default_rng(0)
TV = torch.as_tensor(rng.random((6, d, n)), device=dev, dtype=torch.float32)
ia = torch.as_tensor(rng.integers(0, d, C), device=dev)
ib = torch.as_tensor(rng.integers(0, d, C), device=dev)
log3 = float(np.log(3.0))


def loop_version():
    """Current implementation: gather 6 rows per side, then 8 separate passes."""
    Ta, Tb = TV[:, ia], TV[:, ib]
    ca0, ca1, la0, la1, lla0, lla1 = (Ta[i] for i in range(6))
    cb0, cb1, lb0, lb1, llb0, llb1 = (Tb[i] for i in range(6))
    acc = torch.zeros(C, L.NATOM, dtype=torch.float64, device=dev)
    for a8 in range(L.NATOM):
        rr, rc = L.REFL[a8 % 4]
        lu_ = la1 if rr else la0
        lv_ = lb1 if rc else lb0
        if a8 < 4:
            cu_ = ca1 if rr else ca0
            cv_ = cb1 if rc else cb0
            arg = 1.0 / (cu_ * cu_) + 1.0 / (cv_ * cv_) - 1.0
            term = log3 - 3.0 * (lu_ + lv_) - 2.5 * torch.log(arg)
        else:
            lx_ = lla1 if rr else lla0
            ly_ = llb1 if rc else llb0
            x, y = -lu_, -lv_
            a2 = x * x + y * y
            aa = torch.sqrt(a2)
            term = (-aa - lu_ - lv_ - 1.5 * torch.log(a2) + lx_ + ly_
                    + torch.log(aa + 1.0))
        acc[:, a8] = term.sum(dim=1, dtype=torch.float64)
    return acc


def gather_only():
    Ta, Tb = TV[:, ia], TV[:, ib]
    return Ta.sum(dim=(0, 2), dtype=torch.float64) + Tb.sum(dim=(0, 2), dtype=torch.float64)


def logs_only():
    Ta = TV[:, ia]
    return torch.log(Ta[0] + 1.0).sum(dim=1, dtype=torch.float64)


_compiled = torch.compile(loop_version, dynamic=False)


def bench(fn, name, reps=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    el = (time.perf_counter() - t) / reps
    print(f"{name:<28}{el * 1e3:>9.2f} ms/chunk   "
          f"-> {el * (4950 / C) * 1e3:>8.1f} ms for 4950 pairs")
    return el


print(f"chunk C={C} pairs, n={n}, fp32\n")
bench(gather_only, "gather 6 rows x2 only")
bench(logs_only, "1 log over the chunk")
bench(loop_version, "current per-atom loop")
try:
    bench(_compiled, "torch.compile'd")
except Exception as exc:  # pragma: no cover
    print("compile failed:", type(exc).__name__, exc)

a = loop_version()
b = _compiled()
print("\ncompiled matches loop: max|d| =", float((a - b).abs().max()))
