#!/usr/bin/env python3
"""Debug: compare the GPU data pass and Newton against a numpy float64 reference port."""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/tmp/boats/bc9183750/tmp/opencode/proto")
import level01 as L  # noqa: E402

d, n, seed = 10, 2000, 0
rng = np.random.default_rng(seed)
z = rng.standard_normal((n, d))
x = np.empty_like(z)
x[:, 0] = z[:, 0]
for j in range(1, d):
    x[:, j] = 0.5 * x[:, j - 1] + math.sqrt(0.75) * z[:, j]
u = L.norm_cdf_np(x)

model = L.Model()

# ---- ranks in numpy, same quantised key as radix_rank
q = (np.clip(u, 0.0, 1.0 - 1e-12) * 4294967296.0).astype(np.int64)
perm = np.argsort(q, axis=0, kind="stable")
ranks = np.empty_like(perm)
np.put_along_axis(ranks, perm, np.arange(n)[:, None], axis=0)   # ranks[obs, j] = value rank
ranks = ranks.T.copy()                                          # [d, n]

u_of = (np.arange(n) + 1.0) / (n + 1.0)
z_of = np.clip(L.norm_quantile_np(u_of), -L.ZCLIP, -L.ZCLIP + 2 * L.ZCLIP)


def ref_mhat(a, b):
    """Port of the data pass in pair.cpp::fit_impl (RankAccess), float64, no chunking."""
    ra, rb = ranks[a], ranks[b]
    zu = np.clip(z_of[ra], -L.ZCLIP, L.ZCLIP)
    zv = np.clip(z_of[rb], -L.ZCLIP, L.ZCLIP)
    ui = u_of[ra]
    vi = u_of[rb]
    hu = L.hermite_np(zu)     # [n, NH]
    hv = L.hermite_np(zv)
    Mx = hu.T @ hv            # [NH, NH]
    mhat = np.zeros(L.PF)
    for p in range(L.P0):
        mhat[p] = Mx[model.ij[p], model.ik[p]] / n
    cu0 = np.clip(ui, model.ulo, model.uhi)
    cu1 = np.clip(1.0 - ui, model.ulo, model.uhi)
    cv0 = np.clip(vi, model.ulo, model.uhi)
    cv1 = np.clip(1.0 - vi, model.ulo, model.uhi)
    luu, l1u = np.log(cu0), np.log(cu1)
    luv, l1v = np.log(cv0), np.log(cv1)
    llu0, llu1 = np.log(-luu), np.log(-l1u)
    llv0, llv1 = np.log(-luv), np.log(-l1v)
    for a8 in range(L.NATOM):
        rr, rc = L.REFL[a8 % 4]
        lu_ = l1u if rr else luu
        lv_ = l1v if rc else luv
        if a8 < 4:
            cu_ = cu1 if rr else cu0
            cv_ = cv1 if rc else cv0
            arg = 1.0 / (cu_ * cu_) + 1.0 / (cv_ * cv_) - 1.0
            acc = np.sum(math.log(3.0) - 3.0 * (lu_ + lv_) - 2.5 * np.log(arg))
        else:
            lx_ = llu1 if rr else llu0
            ly_ = llv1 if rc else llv0
            xx, yy = -lu_, -lv_
            a2 = xx * xx + yy * yy
            aa = np.sqrt(a2)
            acc = np.sum(-aa - lu_ - lv_ - 1.5 * np.log(a2) + lx_ + ly_ + np.log(aa + 1.0))
        mhat[L.P0 + a8] = (acc / n - model.amu[a8]) / model.asd[a8]
    return mhat


def ref_newton(mhat, max_iter=50, grad_tol=1e-6, penalty=3.0, ppow=3.0, aweight=1.0):
    """Port of the Newton loop, float64, mirroring pair.cpp exactly."""
    ridge = np.full(L.PF, L.RIDGE)
    scale = penalty / n
    ridge[:L.P0] += scale * (model.ij + model.ik).astype(float) ** ppow
    ridge[L.P0:] += scale * aweight
    Phi, W = model.Phi, model.W

    def objective(th):
        s = Phi @ th
        mx = s.max()
        e = np.exp(s - mx) * W
        Z = e.sum()
        A = math.log(Z) + mx
        f = A - th @ mhat + (ridge * th * th).sum()
        return f, A, e / Z

    theta = np.zeros(L.PF)
    f0, A, e = objective(theta)
    iters = 0
    for _ in range(max_iter):
        mu = Phi.T @ e
        grad = mu - mhat + 2.0 * ridge * theta
        if np.abs(grad).max() < grad_tol:
            break
        As = np.sqrt(np.maximum(e, 0.0))[:, None] * Phi
        H = As.T @ As - np.outer(mu, mu)
        H[np.diag_indices(L.PF)] += 2.0 * ridge + 1e-10
        try:
            Lc = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            break
        step = np.linalg.solve(Lc.T, np.linalg.solve(Lc, grad))
        tls, f_prev, improved = 1.0, f0, False
        for _ in range(30):
            th_new = theta - tls * step
            f1, A1, e1 = objective(th_new)
            if f1 <= f0:
                f0, A, e, improved = f1, A1, e1, True
                break
            tls *= 0.5
        if not improved:
            f0, A, e = objective(theta)
            break
        theta = th_new
        iters += 1
        if f_prev - f0 < 1e-14 * (1.0 + abs(f0)):
            break
    ll = theta @ mhat - A
    return theta, A, ll, iters, ridge


# ---- GPU side
dev = torch.device("cuda")
cols0 = L.rank_columns(u, dev)
tabs = L.StatTables(n, model, dev, torch.float32)
pairs0 = torch.as_tensor(np.array([(a, b) for a in range(d) for b in range(a + 1, d)]),
                         device=dev)
mh0 = L.hermite_stats(cols0, pairs0, tabs.G, model.ij, model.ik, n)
ma0 = L.atom_stats(cols0, pairs0, tabs.T, model, n, 64, torch.float32, dev)
mhat_gpu = torch.cat([mh0, ma0], dim=1).cpu().numpy()
newton = L.Newton(model, dev, dict(max_iter=50, grad_tol=1e-6, penalty=3.0,
                                  penalty_power=3.0, atom_weight=1.0), n)
th0, A0, ll0, edf0, it0, _ = newton.fit(torch.cat([mh0, ma0], dim=1))
th0 = th0.cpu().numpy()
A0 = A0.cpu().numpy()
ll0 = ll0.cpu().numpy()

print("ranks match:", bool((cols0.cpu().numpy() == ranks).all()))

for ci, (a, b) in enumerate([(0, 1), (0, 2), (3, 7)]):
    idx = int(np.where((pairs0.cpu().numpy() == [a, b]).all(axis=1))[0][0])
    ref = ref_mhat(a, b)
    dm = np.abs(mhat_gpu[idx] - ref)
    rth, rA, rll, rit, _ = ref_newton(ref)
    print(f"\npair ({a},{b})  candidate {idx}")
    print(f"  mhat   max|d| {dm.max():.3e}  hermite {dm[:L.P0].max():.3e} "
          f"atoms {dm[L.P0:].max():.3e}")
    print(f"  theta  max|d| gpu-vs-numpyref {np.abs(th0[idx] - rth).max():.3e}")
    print(f"  ll     gpu {ll0[idx]:.12f}  numpyref {rll:.12f}  iters gpu {int(it0[idx])} ref {rit}")

# ---- CPU vine
import atomvine as av  # noqa: E402

vine = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(trunc_lvl=2, num_threads=16))
print(f"\nvine fit_stats {vine.fit_stats}")
for e in vine._edges[0]:
    key = tuple(sorted(e["conditioned"]))
    idx = int(np.where((pairs0.cpu().numpy() == list(key)).all(axis=1))[0][0])
    pc = e["core"].pair_copula
    rth, rA, rll, rit, _ = ref_newton(ref_mhat(*key))
    print(f"edge {key}: cpu ll {pc.mean_loglik:.12f} iters {pc.iterations} "
          f"indep {pc.is_independence} | numpyref ll {rll:.12f} iters {rit} | "
          f"gpu ll {ll0[idx]:.12f} iters {int(it0[idx])}")
    print(f"         |theta cpu-numpyref| {np.abs(np.asarray(pc.parameters) - rth).max():.3e}"
          f"  |theta cpu-gpu| {np.abs(np.asarray(pc.parameters) - th0[idx]).max():.3e}")
