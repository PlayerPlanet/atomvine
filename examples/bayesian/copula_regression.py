# %% [markdown]
# # Copula-residual regression with an ATOMS8 vine
#
# Three outcomes share a common covariate and have normal marginal regressions whose residuals
# are dependent through a multivariate-t copula. The model is fitted in two stages:
#
# 1. Rank-transform residuals from a pilot linear fit and fit an ATOMS8 vine copula to them.
#    This is the dependence term; its structure and pair-copula parameters are held fixed.
# 2. Sample the marginal regression parameters (intercepts, slopes, log scales) with PyMC.
#    The joint density is the product of the normal margin densities times the vine copula
#    density at the marginal CDFs; the copula log-density and its gradient in the uniforms
#    are supplied by `atomvine.pymc.vinecop_potential`, so HMC/NUTS needs one fast table-path
#    gradient evaluation per leapfrog step.
#
# Run:
#     pip install atomvine[pymc] scipy matplotlib
#     python examples/bayesian/copula_regression.py

# %%
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

import atomvine as av

HERE = Path(__file__).resolve().parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=250, help="number of observations")
    p.add_argument("--draws", type=int, default=300, help="posterior draws per chain")
    p.add_argument("--tune", type=int, default=300, help="tuning iterations per chain")
    p.add_argument("--chains", type=int, default=2, help="number of MCMC chains")
    p.add_argument("--target-accept", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--num-threads", type=int, default=2)
    p.add_argument("--out-dir", type=Path, default=HERE)
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


# %%
def simulate_data(n: int, seed: int):
    """Three normal-margin regressions with a t(4)-copula residual dependence."""
    rng = np.random.default_rng(seed)
    d, df, rho = 3, 4.0, 0.55
    x = rng.normal(0.0, 1.0, n)
    alpha = np.array([0.5, -0.3, 0.8])
    beta = np.array([1.0, -0.5, 0.7])
    sigma = np.array([0.8, 1.1, 0.9])
    R = rho ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(R).T
    w = rng.chisquare(df, size=n)
    # t-copula uniforms, converted to standard-normal residuals so the margins are Gaussian.
    u_cop = stats.t.cdf(z / np.sqrt(w / df)[:, None], df)
    eps = stats.norm.ppf(np.clip(u_cop, 1e-12, 1.0 - 1e-12))
    mu = alpha[None, :] + x[:, None] * beta[None, :]
    y = mu + sigma[None, :] * eps
    return {
        "x": x,
        "y": y,
        "alpha": alpha,
        "beta": beta,
        "sigma": sigma,
        "df": df,
        "rho": rho,
    }


def pilot_copula(x: np.ndarray, y: np.ndarray, num_threads: int):
    """Fit the ATOMS8 vine to rank pseudo-observations of pilot regression residuals."""
    n, d = y.shape
    X = np.column_stack([np.ones(n), x])
    resid = np.empty_like(y)
    for j in range(d):
        coef = np.linalg.lstsq(X, y[:, j], rcond=None)[0]
        resid[:, j] = y[:, j] - X @ coef
    u_pilot = av.to_pseudo_obs(resid)
    vine = av.Vinecop.from_data(u_pilot, controls=av.FitControlsVinecop(num_threads=num_threads))
    return vine, u_pilot


# %%
def fit_bayesian_model(data, vine, args):
    try:
        import pymc as pm
        import pytensor.tensor as pt
    except ImportError as e:  # pragma: no cover - optional dependency
        raise SystemExit("This example needs PyMC: pip install 'atomvine[pymc]'") from e
    from atomvine.pymc import vinecop_potential

    y, x = data["y"], data["x"]
    n, d = y.shape
    with pm.Model() as model:
        alpha = pm.Normal("alpha", 0.0, 5.0, shape=d)
        beta = pm.Normal("beta", 0.0, 2.0, shape=d)
        log_sigma = pm.Normal("log_sigma", 0.0, 0.5, shape=d)
        sigma = pm.Deterministic("sigma", pm.math.exp(log_sigma))
        mu = alpha[None, :] + x[:, None] * beta[None, :]
        pm.Normal("y", mu=mu, sigma=sigma, observed=y)
        # Marginal normal CDFs: the uniforms entering the copula.
        u = 0.5 * (1.0 + pt.erf((y - mu) / (sigma[None, :] * np.sqrt(2.0))))
        vinecop_potential(
            "copula_logp",
            vine,
            u,
            method="table",
            num_threads=args.num_threads,
        )
        idata = pm.sample(
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            cores=1,
            target_accept=args.target_accept,
            random_seed=args.seed,
            progressbar=False,
            compute_convergence_checks=False,
        )
    return model, idata


def posterior_summary(idata, name, d):
    vals = np.asarray(idata.posterior[name]).reshape(-1, d)
    q = np.quantile(vals, [0.05, 0.5, 0.95], axis=0)
    return {
        "mean": vals.mean(axis=0).tolist(),
        "q05": q[0].tolist(),
        "median": q[1].tolist(),
        "q95": q[2].tolist(),
        "samples": vals,
    }


def make_plot(data, idata, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = data["y"].shape[1]
    truth = {
        "alpha": data["alpha"],
        "beta": data["beta"],
        "log_sigma": np.log(data["sigma"]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), layout="constrained")
    ax = axes[0]
    labels = []
    ypos = []
    row = 0
    colors = plt.cm.tab10(np.linspace(0, 1, d))
    for name in ("alpha", "beta", "log_sigma"):
        vals = np.asarray(idata.posterior[name]).reshape(-1, d)
        q = np.quantile(vals, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        for j in range(d):
            ax.errorbar(
                q[2, j],
                row,
                xerr=[[q[2, j] - q[0, j]], [q[4, j] - q[2, j]]],
                fmt="o",
                color=colors[j],
                capsize=3,
                lw=1.5,
            )
            ax.plot([q[1, j], q[3, j]], [row, row], color=colors[j], lw=5, alpha=0.35)
            ax.plot(truth[name][j], row, marker="D", color="black", ms=5)
            labels.append(f"{name}[{j}]")
            ypos.append(row)
            row += 1
        row += 0.4
    ax.set_yticks(ypos, labels)
    ax.invert_yaxis()
    ax.axvline(0.0, color="0.8", lw=0.8, zorder=0)
    ax.set_title("Posterior parameter intervals (black diamond = truth)")
    ax.set_xlabel("value")

    ax = axes[1]
    x = data["x"]
    y0 = data["y"][:, 0]
    xg = np.linspace(x.min(), x.max(), 80)
    a = np.asarray(idata.posterior["alpha"]).reshape(-1, d)[:, 0]
    b = np.asarray(idata.posterior["beta"]).reshape(-1, d)[:, 0]
    lines = a[:, None] + b[:, None] * xg[None, :]
    q = np.quantile(lines, [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(xg, q[0], q[2], color="tab:blue", alpha=0.25, label="90% posterior band")
    ax.plot(xg, q[1], color="tab:blue", lw=2, label="posterior median")
    ax.plot(
        xg,
        data["alpha"][0] + data["beta"][0] * xg,
        color="black",
        ls="--",
        lw=1.2,
        label="truth",
    )
    ax.scatter(x, y0, s=12, color="0.25", alpha=0.55, label="observations")
    ax.set_title("Outcome 0: regression line")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# %%
def main(argv=None):
    args = parse_args(argv)
    t0 = time.perf_counter()
    data = simulate_data(args.n, args.seed)
    vine, _ = pilot_copula(data["x"], data["y"], args.num_threads)
    t_vine = time.perf_counter() - t0
    print(
        f"Pilot ATOMS8 vine: d={vine.dim}, trunc_lvl={vine.trunc_lvl}, "
        f"npars={vine.npars}, fit in {t_vine:.2f}s"
    )
    t1 = time.perf_counter()
    model, idata = fit_bayesian_model(data, vine, args)
    t_mcmc = time.perf_counter() - t1
    print(f"PyMC NUTS: {args.chains} chains x {args.draws} draws ({args.tune} tune), {t_mcmc:.1f}s")

    d = data["y"].shape[1]
    summary = {}
    for name in ("alpha", "beta", "sigma"):
        s = posterior_summary(idata, name, d)
        summary[name] = {k: v for k, v in s.items() if k != "samples"}
        print(f"{name:9s} truth={np.round(data[name], 3)}")
        print(
            f"          median={np.round(s['median'], 3)} "
            f"90%=[{np.round(s['q05'], 3)}, {np.round(s['q95'], 3)}]"
        )
    out = {
        "seed": args.seed,
        "n": args.n,
        "vine": {
            "dim": vine.dim,
            "trunc_lvl": vine.trunc_lvl,
            "npars": vine.npars,
            "matrix": vine.matrix.tolist(),
        },
        "truth": {
            "alpha": data["alpha"].tolist(),
            "beta": data["beta"].tolist(),
            "sigma": data["sigma"].tolist(),
        },
        "posterior": summary,
        "n_draws": args.draws,
        "n_tune": args.tune,
        "n_chains": args.chains,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.out_dir / "copula_regression_results.json"
    result_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {result_path}")
    if not args.no_plot:
        plot_path = args.out_dir / "copula_regression.png"
        make_plot(data, idata, plot_path)
        print(f"Wrote {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
