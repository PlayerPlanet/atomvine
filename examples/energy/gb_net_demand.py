# %% [markdown]
# # Can you refit a whole vine at every half-hour? GB regional net demand, 2018
#
# Schulz, Hanck, Hirsch and Ziel (2026), "Online Conditional Vine Copulas: Forecasting Electricity
# Demand" (arXiv:2610.23119) forecast half-hourly electricity net demand jointly for five macro
# regions of Great Britain, one step ahead, over the test year 2018. Batch re-estimation, they
# write, "makes them computationally slow in large-scale forecasting applications"; their online
# update takes about two seconds per step for the conditional vine, and the batch benchmark is
# refitted only twelve times a year.
#
# Here the question is narrower: if fitting a vine is cheap, can you simply refit the whole vine
# from scratch, structure and all, at every one of the 15,936 half-hourly steps, on all data seen
# so far? How long does each refit take, and does the forecast beat simpler dependence models?
#
# All dependence models share one marginal model (a Gaussian location-scale regression per
# region, refitted monthly) and differ only in the copula:
#
# - independence,
# - Gaussian copula, refitted monthly and at every step,
# - atomvine (ATOMS8 R-vine, structure selected afresh), refitted monthly and at every step.
#
# Scores as in the paper: energy score, variogram score (p = 0.5), Dawid-Sebastiani score and log
# score. Differences come with Diebold-Mariano intervals (Newey-West, 48 lags, as in the paper).
#
# Data: Gioia and Fasiolo's replication package (Zenodo, doi:10.5281/zenodo.13330081, CC-BY-4.0),
# file `GSPGroup_NetD_final.RData`. It is not redistributed with atomvine; see README.md.
#
# Run:  pip install atomvine pandas scipy matplotlib
#       python examples/energy/gb_net_demand.py --quick          (three test days, under a minute)
#       python examples/energy/gb_net_demand.py                  (all of 2018, ~35 min, 10 cores)
# Open in VS Code or Jupyter (the `# %%` markers make it a notebook).

# %%
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import atomvine as av

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rdata_lite import read_rdata, to_python  # noqa: E402

# Macro regions, north to south, read off Figure 4 of Schulz et al. (2026). GSP group letters:
# A East England, B East Midlands, C London, D Merseyside & N Wales, E West Midlands,
# F NE England, G NW England, H Southern England, J SE England, K South Wales, L SW England,
# M Yorkshire, N South Scotland, P North Scotland.
REGIONS = {
    "Scotland": ["N", "P"],
    "Northern": ["F", "G", "M", "D"],
    "Midlands": ["K", "E", "B", "A"],
    "London": ["C"],
    "Southern": ["J", "H", "L"],
}
WEEKDAYS = {"Mon", "Tue", "Wed", "Thu", "Fri"}
EPS = 1e-7


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=Path,
        default=HERE / "data" / "GSPGroup_NetD_final.RData",
        help="path to GSPGroup_NetD_final.RData from the Zenodo package",
    )
    p.add_argument("--quick", action="store_true", help="first three days of 2018 only, 500 draws")
    p.add_argument("--days", type=int, default=None, help="limit the test period to N days")
    p.add_argument(
        "--every",
        type=int,
        default=1,
        help="per-step models refit every N half-hours (default 1: every step)",
    )
    p.add_argument("--draws", type=int, default=1000, help="predictive draws per step")
    p.add_argument("--threads", type=int, default=0, help="atomvine fit threads (0: all)")
    p.add_argument(
        "--results",
        type=Path,
        default=HERE / "data" / "gb_net_demand_steps.csv",
        help="where to write per-step scores and timings",
    )
    p.add_argument("--lags", type=int, default=48, help="Newey-West lags for the DM intervals")
    p.add_argument("--replot", action="store_true", help="read --results and only summarise/plot")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)
    if args.quick:
        args.days = args.days or 3
        args.draws = min(args.draws, 500)
    return args


# %% [markdown]
# ## Data
#
# `NodeData1` is an R list of 14 data tables, one per Grid Supply Point (GSP) group, with
# half-hourly net demand (`node`, MW) from 17 January 2014 to 31 December 2018, weather forecast
# covariates and calendar variables. pyreadr cannot read R lists, so a small reader
# (`rdata_lite.py`) decodes the file. It only decodes vectors and lists; nothing in the file is
# evaluated.
#
# Aggregation follows Table 7 of the paper: net demand, solar proxy summed; temperature, rain and
# wind speed averaged; calendar variables from one GSP per region. Net demand is in GW.


# %%
def load_regions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} not found: download the Zenodo package, see README.md")
    gsp = to_python(read_rdata(path)["NodeData1"])
    base = gsp["A"]
    for g in gsp.values():
        assert (g["targetTime"].to_numpy() == base["targetTime"].to_numpy()).all()
    out = {
        "time": base["targetTime"].to_numpy(),
        "trend": base["t"].to_numpy(),
        "tod": base["clock_hour"].to_numpy(),
        "doy": base["doy"].to_numpy().astype(float),
        "n2ex": base["n2ex"].to_numpy(),
        "wcap": base["EMBEDDED_WIND_CAPACITY"].to_numpy().astype(float) / 1000,
    }
    for r, letters in REGIONS.items():
        g = [gsp[k] for k in letters]
        mean = lambda c, g=g: np.mean([x[c].to_numpy() for x in g], axis=0)  # noqa: E731
        total = lambda c, g=g: np.sum([x[c].to_numpy() for x in g], axis=0)  # noqa: E731
        out[f"y_{r}"] = total("node") / 1000
        out[f"lag_{r}"] = total("node_L1") / 1000  # net demand 24 hours earlier
        out[f"temp_{r}"] = mean("x2T_weighted.mean_p_max_point") - 273.15
        out[f"temps_{r}"] = mean("x2Tsm_point") - 273.15  # 48 h smoothed temperature
        out[f"rain_{r}"] = mean("TP_weighted.mean_cell") * 1000
        out[f"irr_{r}"] = total("SSRD_mean_2_Cap") / 1e6  # irradiance x embedded solar capacity
        out[f"wsp10_{r}"] = mean("WindSpd10_weighted.mean_cell")
        out[f"wsp100_{r}"] = mean("WindSpd100_weighted.mean_cell")
        out[f"dow_{r}"] = np.asarray(g[0]["dow_RpH"], dtype=object)  # weekday or bank holiday
        out[f"shol_{r}"] = np.asarray(g[0]["School_Hol"], dtype=object)
    df = pd.DataFrame(out)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


# %% [markdown]
# ## Marginal model
#
# The paper's margins are ridge-penalised Gaussian GAMLSS-type regressions with spline effects of
# 17 covariates, updated online. This example uses a simpler stand-in with the same covariates:
# a Gaussian location-scale model per region whose mean is a linear regression on calendar
# Fourier terms, day-type dummies, the 24-hour lag, polynomial weather terms and wind power
# proxies, and whose log variance is a regression of the log squared residuals on a smaller
# design. Both are refitted at the start of every test month on all data before it, the
# paper's "repeated batch" scheme for margins. Every copula model sees the same margins, so the
# score differences below come from the dependence model alone.


# %%
def fourier(x, period, k):
    a = 2 * np.pi * np.asarray(x) / period
    return np.column_stack([f(j * a) for j in range(1, k + 1) for f in (np.sin, np.cos)])


def mean_design(df: pd.DataFrame, r: str, levels: dict) -> np.ndarray:
    dow, shol = df[f"dow_{r}"].to_numpy(), df[f"shol_{r}"].to_numpy()
    offday = (~np.isin(dow, list(WEEKDAYS))).astype(float)[:, None]
    inschool = (shol != "N").astype(float)[:, None]
    tod = fourier(df["tod"], 24, 8)
    temp, temps = df[f"temp_{r}"].to_numpy(), df[f"temps_{r}"].to_numpy()
    wind = df["wcap"].to_numpy() * df[f"wsp100_{r}"].to_numpy()
    w100 = df[f"wsp100_{r}"].to_numpy()
    irr = df[f"irr_{r}"].to_numpy()
    cols = [
        np.ones(len(df)),
        df["trend"],
        df["trend"] ** 2,
        df[f"lag_{r}"],
        *[(dow == lv).astype(float) for lv in levels["dow"][1:]],
        *[(shol == lv).astype(float) for lv in levels["shol"][1:]],
        tod,
        tod[:, :8] * offday,
        tod[:, :6] * inschool,
        fourier(df["doy"], 365.25, 3),
        df["n2ex"],
        df["n2ex"] ** 2,
        temp,
        temp**2,
        temp**3,
        temps,
        temps**2,
        tod[:, :4] * temp[:, None],
        df[f"rain_{r}"],
        irr,
        irr**2,
        tod[:, :4] * irr[:, None],
        df[f"wsp10_{r}"],
        wind,
        wind * w100,
        wind * w100**2,
    ]
    return np.column_stack(cols).astype(float)


def scale_design(df: pd.DataFrame, r: str) -> np.ndarray:
    dow = df[f"dow_{r}"].to_numpy()
    offday = (~np.isin(dow, list(WEEKDAYS))).astype(float)
    tod = fourier(df["tod"], 24, 3)
    return np.column_stack(
        [
            np.ones(len(df)),
            tod,
            offday,
            tod[:, :2] * offday[:, None],
            fourier(df["doy"], 365.25, 2),
            df[f"temp_{r}"],
            df["wcap"] * df[f"wsp100_{r}"],
            df[f"irr_{r}"],
        ]
    ).astype(float)


def ridge(X, y, lam=1.0):
    """Least squares on standardised columns (column 0 is the intercept, unpenalised)."""
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0)
    sd[sd < 1e-9] = 1.0
    Xs = np.column_stack([X[:, 0], (X[:, 1:] - mu) / sd])
    P = lam * np.eye(X.shape[1])
    P[0, 0] = 0.0
    b = np.linalg.solve(Xs.T @ Xs + P, Xs.T @ y)
    return lambda Xn: np.column_stack([Xn[:, 0], (Xn[:, 1:] - mu) / sd]) @ b


class Margins:
    """Gaussian location-scale regression for every region, fitted on `train`."""

    def __init__(self, df: pd.DataFrame, train: np.ndarray, levels: dict):
        self.levels, self.parts = levels, {}
        tr = df[train]
        for r in REGIONS:
            Xm, y = mean_design(tr, r, levels), tr[f"y_{r}"].to_numpy()
            mean = ridge(Xm, y)
            res = y - mean(Xm)
            Xs = scale_design(tr, r)
            logvar = ridge(Xs, np.log(res**2 + 1e-8))
            c = np.mean(res**2 / np.exp(logvar(Xs)))  # calibrate the scale
            self.parts[r] = (mean, logvar, c)

    def predict(self, df: pd.DataFrame):
        mu, sig = [], []
        for r, (mean, logvar, c) in self.parts.items():
            mu.append(mean(mean_design(df, r, self.levels)))
            sig.append(np.sqrt(c * np.exp(logvar(scale_design(df, r)))))
        return np.column_stack(mu), np.column_stack(sig)


# %% [markdown]
# ## Dependence models
#
# Pseudo-observations are the probability integral transforms of the marginal model,
# `u = Phi((y - mu) / sigma)`, as in equation (11) of the paper. In-sample transforms are used for
# the months already fitted; within a test month each new observation is transformed with the
# current (out-of-sample) margins and appended. Every copula is fitted to all observations seen
# so far, from January 2014 on (about 67,000 half-hours at the start of 2018, 83,000 at the end).
#
# - Gaussian copula: the correlation matrix of the normal scores.
# - atomvine: `Vinecop.from_data` with default controls: Dissmann structure selection over all
#   pairs, an ATOMS8 pair copula per edge, AIC choice against independence. The paper instead
#   fixes a north-to-south D-vine and chooses among five parametric families.


# %%
def gauss_logc(R, z):
    Ri = np.linalg.inv(R)
    return -0.5 * np.linalg.slogdet(R)[1] - 0.5 * z @ (Ri - np.eye(len(z))) @ z


def fit_vine(U, threads):
    return av.Vinecop.from_data(U, controls=av.FitControlsVinecop(num_threads=threads))


# %% [markdown]
# ## Scores
#
# For each step and model we draw `M` vectors from the predictive distribution (copula draws
# pushed through the Gaussian margins) and compute, in GW:
#
# - energy score (ES), from the draws;
# - variogram score with p = 0.5 (VS), unit weights, each unordered region pair once;
# - Dawid-Sebastiani score (DSS), from the mean and covariance of the draws;
# - log score (LS), exactly: minus the marginal log densities minus the copula log density.
#
# Lower is better for all four.


# %%
def score_step(y, mu, sig, zdraws, logc):
    X = mu + sig * zdraws
    es = (
        np.linalg.norm(X - y, axis=1).mean()
        - 0.5 * np.linalg.norm(X - np.roll(X, 1, 0), axis=1).mean()
    )
    i, j = np.triu_indices(len(y), 1)
    vs = np.sum((np.abs(y[i] - y[j]) ** 0.5 - (np.abs(X[:, i] - X[:, j]) ** 0.5).mean(0)) ** 2)
    m, S = X.mean(0), np.cov(X, rowvar=False)
    dss = np.linalg.slogdet(S)[1] + (y - m) @ np.linalg.solve(S, y - m)
    z = (y - mu) / sig
    ls = -(np.sum(norm.logpdf(z) - np.log(sig)) + logc)
    return es, vs, dss, ls


# %% [markdown]
# ## Rolling forecast over 2018

# %%
MODELS = [
    "independence",
    "Gaussian, monthly",
    "Gaussian, every step",
    "atomvine, monthly",
    "atomvine, every step",
]


def run(df: pd.DataFrame, args) -> pd.DataFrame:
    d = len(REGIONS)
    Y = df[[f"y_{r}" for r in REGIONS]].to_numpy()
    levels = {
        "dow": sorted(set(df["dow_Scotland"]).union(*[set(df[f"dow_{r}"]) for r in REGIONS])),
        "shol": ["N"] + sorted(set(df["shol_Scotland"]) - {"N"}),
    }
    levels["dow"] = ["Mon"] + [v for v in levels["dow"] if v != "Mon"]
    test = (df["time"] >= pd.Timestamp("2018-01-01", tz="UTC")).to_numpy()
    if args.days:
        test = (
            test
            & (
                df["time"] < pd.Timestamp("2018-01-01", tz="UTC") + pd.Timedelta(days=args.days)
            ).to_numpy()
        )
    month = df["time"].dt.tz_convert(None).dt.to_period("M").to_numpy()
    rng = np.random.default_rng(2018)
    rows = []
    for mth in pd.unique(month[test]):
        hist = np.arange(len(df)) < np.flatnonzero(month == mth)[0]
        cur = np.flatnonzero((month == mth) & test)
        t0 = time.perf_counter()
        margins = Margins(df, hist, levels)
        t_marg = time.perf_counter() - t0
        idx = np.concatenate([np.flatnonzero(hist), cur])
        mu, sig = margins.predict(df.iloc[idx])
        Z = (Y[idx] - mu) / sig
        U = np.clip(norm.cdf(Z), EPS, 1 - EPS)
        Z = norm.ppf(U)
        n0 = int(hist.sum())

        t0 = time.perf_counter()
        R_month = np.corrcoef(Z[:n0], rowvar=False)
        t_gm = time.perf_counter() - t0
        t0 = time.perf_counter()
        vine_month = fit_vine(U[:n0], args.threads)
        t_vm = time.perf_counter() - t0
        print(
            f"{mth}: margins {t_marg:.1f} s, monthly vine on n = {n0:,} in {t_vm:.3f} s, "
            f"{len(cur)} steps",
            flush=True,
        )

        for k in range(len(cur)):
            n = n0 + k
            t_gs = t_vs = np.nan
            if k % args.every == 0:
                t0 = time.perf_counter()
                R_step = np.corrcoef(Z[:n], rowvar=False)
                t_gs = time.perf_counter() - t0
                t0 = time.perf_counter()
                vine_step = fit_vine(U[:n], args.threads)
                t_vs = time.perf_counter() - t0
            y, m_, s_, z, u = Y[idx[n]], mu[n], sig[n], Z[n], U[n]
            seed = int(rng.integers(2**31))
            g = np.random.default_rng(seed).standard_normal((args.draws, d))
            sims = {
                "independence": (g, 0.0),
                "Gaussian, monthly": (g @ np.linalg.cholesky(R_month).T, gauss_logc(R_month, z)),
                "Gaussian, every step": (g @ np.linalg.cholesky(R_step).T, gauss_logc(R_step, z)),
            }
            for name, v in (("atomvine, monthly", vine_month), ("atomvine, every step", vine_step)):
                ud = np.clip(v.simulate(args.draws, seeds=[seed]), EPS, 1 - EPS)
                sims[name] = (norm.ppf(ud), float(v.logpdf(u[None, :])[0]))
            row = {
                "time": df["time"].iloc[idx[n]],
                "n_fit": n,
                "t_gauss_step": t_gs,
                "t_vine_step": t_vs,
                "t_gauss_month": t_gm if k == 0 else np.nan,
                "t_vine_month": t_vm if k == 0 else np.nan,
            }
            for name, (zd, lc) in sims.items():
                for s, val in zip(
                    ("ES", "VS", "DSS", "LS"), score_step(y, m_, s_, zd, lc), strict=True
                ):
                    row[f"{s}|{name}"] = val
            row.update(
                {f"z_{r}": z[j] for j, r in enumerate(REGIONS)}
            )  # out-of-sample PIT, normal scale
            rows.append(row)
            if k and k % 480 == 0:
                print(f"  step {k}: last refit {t_vs:.3f} s", flush=True)
    return pd.DataFrame(rows)


# %% [markdown]
# ## Comparison
#
# Mean scores, and the mean difference to the Gaussian copula refitted every step with a 95%
# Diebold-Mariano interval (Newey-West variance, 48 lags = one day, as in the paper). Negative
# differences favour the model.


# %%
def newey_west_se(x, lags=48):
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    s = x @ x / n
    for lag in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - lag / (lags + 1)) * (x[lag:] @ x[:-lag]) / n
    return np.sqrt(s / n)


def summarise(res: pd.DataFrame, ref="Gaussian, every step", lags=48):
    print(f"\n{len(res)} half-hourly steps, {res['time'].iloc[0]} to {res['time'].iloc[-1]}")
    print(
        "Mean score (lower is better); below: difference to the Gaussian copula refitted every "
        f"step, 95% DM interval (Newey-West, {lags} lags)"
    )
    head = f"{'model':22s}" + "".join(f"{s:>26s}" for s in ("ES", "VS0.5", "DSS", "LS"))
    print(head)
    table = {}
    for m in MODELS:
        line, diffs = f"{m:22s}", f"{'':22s}"
        for s in ("ES", "VS", "DSS", "LS"):
            x = res[f"{s}|{m}"].to_numpy()
            line += f"{x.mean():26.4f}"
            if m == ref:
                diffs += f"{'(reference)':>26s}"
                table[(m, s)] = (x.mean(), None)
                continue
            dlt = x - res[f"{s}|{ref}"].to_numpy()
            se = newey_west_se(dlt, lags)
            diffs += (
                f"{dlt.mean():+11.4f} [{dlt.mean() - 1.96 * se:+.4f},{dlt.mean() + 1.96 * se:+.4f}]"
            )
            table[(m, s)] = (x.mean(), (dlt.mean(), se))
        print(line)
        print(diffs)
    return table


def timing(res: pd.DataFrame):
    print("\nWall-clock per refit (s)")
    print(f"{'model':22s}{'refits':>8s}{'median':>10s}{'p95':>10s}{'max':>10s}{'total':>10s}")
    for name, col in (
        ("Gaussian, monthly", "t_gauss_month"),
        ("Gaussian, every step", "t_gauss_step"),
        ("atomvine, monthly", "t_vine_month"),
        ("atomvine, every step", "t_vine_step"),
    ):
        t = res[col].dropna().to_numpy()
        print(
            f"{name:22s}{len(t):8d}{np.median(t):10.4f}{np.percentile(t, 95):10.4f}"
            f"{t.max():10.4f}{t.sum():10.1f}"
        )


# %% [markdown]
# ## Run


# %%
def main(argv=None):
    args = parse_args(argv)
    if args.replot:
        res = pd.read_csv(args.results, parse_dates=["time"])
    else:
        load = (lambda: os.getloadavg()[0]) if hasattr(os, "getloadavg") else (lambda: float("nan"))
        t0 = time.perf_counter()
        df = load_regions(args.data)
        print(
            f"loaded {len(df):,} half-hours x {len(REGIONS)} regions in "
            f"{time.perf_counter() - t0:.1f} s; atomvine {av.__version__} ({av.kernel_name()}), "
            f"{os.cpu_count()} CPUs, load average {load():.2f}"
        )
        t0 = time.perf_counter()
        res = run(df, args)
        print(f"test loop: {time.perf_counter() - t0:.0f} s, load average {load():.2f}")
        args.results.parent.mkdir(exist_ok=True)
        res.to_csv(args.results, index=False)
    table = summarise(res, lags=args.lags)
    z = res[[f"z_{r}" for r in REGIONS]].to_numpy()
    print(
        "\nOut-of-sample normal scores by region (ideal: mean 0, sd 1): "
        + ", ".join(
            f"{r} {m:+.2f}/{s:.2f}" for r, m, s in zip(REGIONS, z.mean(0), z.std(0), strict=True)
        )
    )
    timing(res)
    if not args.no_plot:
        plot(res, args)
    return res, table


# %% [markdown]
# ## Figure


# %%
def plot(res: pd.DataFrame, args):
    import matplotlib.pyplot as plt

    try:
        import scienceplots  # noqa: F401

        plt.style.use(["science", "no-latex"])
    except ImportError:
        pass
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axes[0]
    t = res.dropna(subset=["t_vine_step"])
    ax.plot(t["time"], t["t_vine_step"], ".", ms=0.6, color="C0", alpha=0.3, rasterized=True)
    daily = t.set_index("time")["t_vine_step"].resample("D").median()
    ax.plot(
        daily.index, daily.to_numpy(), color="k", lw=0.8, label="atomvine full refit, daily median"
    )
    ax.axhline(1.85, color="C3", lw=0.9, ls="--", label="paper (other setup): online M+CVC, 1.85 s")
    ax.axhline(0.42, color="C1", lw=0.9, ls=":", label="paper (other setup): online M+VC, 0.42 s")
    ax.set_yscale("log")
    ax.set_ylabel("seconds per step")
    ax.set_title("cost per half-hourly step")
    ax.legend(fontsize=6, frameon=False, loc="center right")
    ax.tick_params(axis="x", labelrotation=30, labelsize=6)
    ax = axes[1]
    ref = res["LS|Gaussian, every step"].to_numpy()
    for i, m in enumerate(MODELS):
        if m in ("Gaussian, every step", "independence"):  # independence is far off the scale
            continue
        ax.plot(
            res["time"], np.cumsum(res[f"LS|{m}"].to_numpy() - ref), lw=1, color=f"C{i}", label=m
        )
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_ylabel("cumulative difference, nats (lower is better)")
    ax.set_title("log score minus Gaussian refitted every step")
    ax.legend(fontsize=6, frameon=False)
    ax.tick_params(axis="x", labelrotation=30, labelsize=6)
    fig.tight_layout()
    out = HERE / ("gb_net_demand_quick.png" if args.quick else "gb_net_demand.png")
    fig.savefig(out, dpi=200)
    print(f"\nwrote {out}")


# %%
if __name__ == "__main__":
    main()
