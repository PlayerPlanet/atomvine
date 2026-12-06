# %% [markdown]
# # Does credit spread out more after an equity crash than after a rally?
#
# Equity factor: weekly returns of URTH (MSCI World). Credit factor: HYG returns minus LQD returns
# (high yield over investment grade). The question, suggested by Artur Sepp: after a sharp equity
# sell-off, is the credit factor more dispersed on the downside than after an equally large rally?
#
# A Gaussian copula, the dependence behind any fixed-covariance stress test, makes the two cases
# mirror images. So we compare the credit band after the worst 10% of equity weeks with the band
# after the best 10%, under three dependence models that share the same margins:
#
# - the data itself (empirical buckets),
# - a Gaussian copula fitted to normal scores,
# - atomvine's ATOMS8 pair copula (same week) or vine (next week).
#
# Statistic: width of the 5-95% credit band after crashes minus its width after rallies, in units
# of credit volatility. A block bootstrap refits every model on each resample; atomvine fits are
# fast enough that this takes seconds.
#
# Run:  pip install atomvine yfinance pandas scipy matplotlib
#       python examples/finance/equity_credit_stress.py            (weekly, about 3 minutes)
#       python examples/finance/equity_credit_stress.py --freq daily --block 20
# Open in VS Code or Jupyter (the `# %%` markers make it a notebook).

# %%
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

import atomvine as av

HERE = Path(__file__).resolve().parent
TICKERS = ["URTH", "HYG", "LQD"]
QUANTILES = np.array([0.05, 0.5, 0.95])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freq", choices=["weekly", "daily"], default="weekly")
    p.add_argument("--tail", type=float, default=0.10, help="equity bucket size (default 10%%)")
    p.add_argument("--boot", type=int, default=500, help="bootstrap resamples")
    p.add_argument("--block", type=int, default=8, help="bootstrap block length in periods")
    p.add_argument("--nsim", type=int, default=50_000, help="model draws per fit")
    p.add_argument("--lam", type=float, default=0.94, help="EWMA volatility decay")
    p.add_argument("--refresh", action="store_true", help="download prices again")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


# %% [markdown]
# ## Data
#
# Adjusted closes (dividends reinvested, which matters for bond ETFs) from Yahoo Finance via
# `yfinance`, cached in `data/` next to this file. The data are not redistributed with atomvine.


# %%
def load_prices(refresh: bool = False):
    import pandas as pd

    cache = HERE / "data" / "prices.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    import yfinance as yf

    px = yf.download(TICKERS, start="2000-01-01", auto_adjust=True, progress=False)["Close"]
    px = px[TICKERS].dropna()
    cache.parent.mkdir(exist_ok=True)
    px.to_csv(cache)
    return px


def factor_returns(px, freq: str):
    if freq == "weekly":
        px = px.resample("W-FRI").last().dropna()
    r = np.log(px).diff().dropna()
    eq = r["URTH"].to_numpy()
    cr = (r["HYG"] - r["LQD"]).to_numpy()
    return r.index, eq, cr


# %% [markdown]
# ## Volatility filter
#
# Volatility clusters, and a crash week usually arrives in a high-volatility regime. Without a
# filter the copula would mostly see that regime change. An EWMA (RiskMetrics) filter divides each
# return by its volatility forecast from the previous period, so the copula sees dependence only.


# %%
def ewma_standardise(r: np.ndarray, lam: float, warmup: int = 26) -> np.ndarray:
    var = np.empty_like(r)
    var[0] = r[:warmup].var()
    for t in range(1, len(r)):
        var[t] = lam * var[t - 1] + (1 - lam) * r[t - 1] ** 2
    return (r / np.sqrt(var))[warmup:]


# %% [markdown]
# ## Conditional credit bands
#
# Every model is turned into the same object: the 5%, 50% and 95% quantiles of the standardised
# credit factor among the worst (crash) and best (rally) `tail` share of equity periods. Model
# draws are mapped back through the empirical credit distribution, so the three models differ in
# their dependence only.


# %%
def bands_from_uniforms(u_eq, u_cr, z_cr, tail):
    """Credit quantiles (in z units) given equity in the lower and upper `tail` bucket."""
    out = {}
    for name, mask in (("crash", u_eq <= tail), ("rally", u_eq >= 1 - tail)):
        out[name] = np.quantile(z_cr, np.quantile(u_cr[mask], QUANTILES))
    return out


def gaussian_draws(u, nsim, seed):
    s = norm.ppf(u)
    corr = np.corrcoef(s, rowvar=False)
    rng = np.random.default_rng(seed)
    return norm.cdf(rng.multivariate_normal(np.zeros(len(corr)), corr, size=nsim))


def all_bands(z, tail, nsim, seed):
    """Credit bands per model.

    z has columns (equity, credit) or (equity, credit, next-period credit).
    """
    u = av.to_pseudo_obs(z)
    target = z.shape[1] - 1  # the credit column we look at
    z_cr = z[:, target]
    res = {"data": bands_from_uniforms(u[:, 0], u[:, target], z_cr, tail)}
    g = gaussian_draws(u, nsim, seed)
    res["Gaussian copula"] = bands_from_uniforms(g[:, 0], g[:, target], z_cr, tail)
    if z.shape[1] == 2:
        sim = av.Bicop.from_data(u).simulate(nsim, seeds=[seed])
    else:
        sim = av.Vinecop.from_data(u).simulate(nsim, seeds=[seed])
    res["atomvine"] = bands_from_uniforms(sim[:, 0], sim[:, target], z_cr, tail)
    return res


def asymmetry(b):
    """Width of the crash band minus width of the rally band (positive: wider after crashes)."""
    w = lambda q: q[2] - q[0]  # noqa: E731
    return w(b["crash"]) - w(b["rally"])


# %% [markdown]
# ## Block bootstrap
#
# Moving blocks keep the short-range dependence the filter leaves behind. Every resample refits
# all three models from scratch.


# %%
def block_bootstrap(z, args, seed=0):
    rng = np.random.default_rng(seed)
    n = len(z)
    nblocks = int(np.ceil(n / args.block))
    stats = {m: [] for m in ("data", "Gaussian copula", "atomvine")}
    for b in range(args.boot):
        starts = rng.integers(0, n - args.block + 1, size=nblocks)
        idx = (starts[:, None] + np.arange(args.block)).ravel()[:n]
        res = all_bands(z[idx], args.tail, args.nsim, seed=1_000 + b)
        for m, v in res.items():
            stats[m].append(asymmetry(v))
    return {m: np.array(v) for m, v in stats.items()}


# %% [markdown]
# ## Run


# %%
def main(argv=None):
    args = parse_args(argv)
    px = load_prices(args.refresh)
    dates, eq, cr = factor_returns(px, args.freq)
    z_eq, z_cr = ewma_standardise(eq, args.lam), ewma_standardise(cr, args.lam)
    dates = dates[26:]
    print(f"{args.freq} returns {dates[0].date()} to {dates[-1].date()}: n = {len(z_eq)}")

    horizons = {
        "same period": np.column_stack([z_eq, z_cr]),
        "next period": np.column_stack([z_eq[:-1], z_cr[:-1], z_cr[1:]]),
    }
    results = {}
    for h, z in horizons.items():
        point = all_bands(z, args.tail, args.nsim, seed=1)
        if args.boot == 0:
            results[h] = (point, None)
            continue
        t0 = time.perf_counter()
        boot = block_bootstrap(z, args)
        secs = time.perf_counter() - t0
        results[h] = (point, boot)
        print(f"\n{h}: credit band width after crash minus after rally (credit vol units)")
        print(f"  {args.boot} bootstrap refits of every model in {secs:.1f} s")
        for m, b in point.items():
            lo, hi = np.percentile(boot[m], [2.5, 97.5])
            cb, rb = b["crash"], b["rally"]
            print(
                f"  {m:16s} {asymmetry(b):+.2f}  [{lo:+.2f}, {hi:+.2f}]"
                f"   crash 5/50/95% {cb[0]:+.2f} {cb[1]:+.2f} {cb[2]:+.2f}"
                f"   rally {rb[0]:+.2f} {rb[1]:+.2f} {rb[2]:+.2f}"
            )
    if not args.no_plot:
        plot(results, args)
    return results


# %% [markdown]
# ## Figure


# %%
def plot(results, args):
    import matplotlib.pyplot as plt

    try:
        import scienceplots  # noqa: F401

        plt.style.use(["science", "no-latex"])
    except ImportError:
        pass
    models = ["data", "Gaussian copula", "atomvine"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (h, (point, _)) in zip(axes, results.items(), strict=True):
        for i, m in enumerate(models):
            for j, (case, colour) in enumerate((("crash", "C3"), ("rally", "C0"))):
                q = point[m][case]
                x = i + (j - 0.5) * 0.28
                ax.vlines(x, q[0], q[2], color=colour, lw=2.2)
                ax.plot(x, q[1], "o", color=colour, ms=4)
        ax.set_xticks(range(len(models)), models)
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_title(f"credit, {h}")
    axes[0].set_ylabel("credit factor, vol units")
    worst = f"after the worst {args.tail:.0%} of equity periods"
    axes[0].plot([], [], color="C3", lw=2.2, label=worst)
    axes[0].plot([], [], color="C0", lw=2.2, label=f"after the best {args.tail:.0%}")
    fig.legend(loc="lower center", ncol=2, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = HERE / f"equity_credit_stress_{args.freq}.png"
    fig.savefig(out, dpi=200)
    print(f"\nwrote {out.relative_to(HERE.parent.parent)}")


# %%
if __name__ == "__main__":
    main()
