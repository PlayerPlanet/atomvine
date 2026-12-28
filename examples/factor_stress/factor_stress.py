# %% [markdown]
# # Factor stress testing: vine vs Gaussian copula
#
# A stress test asks what happens to a portfolio when a risk factor moves into its tail. A
# Gaussian copula assumes linear correlation on normal scores, so its conditional tails are
# symmetric and fixed by one correlation matrix. A vine copula with ATOMS8 pair copulas can
# capture nonlinear and asymmetric tail dependence instead. How much do the two disagree?
#
# The market here is a deterministic synthetic five-factor model with two hidden regimes:
#
# - calm (88% of days): Gaussian global growth factor plus an independent rates factor;
# - stress (12% of days): a common heavy-tailed (Student-t) shock shifted down, higher
#   loadings, and a negative rates loading (flight to quality).
#
# Both copulas are fitted to the same 4,000 pseudo-observations and share empirical margins.
# We then condition on factor tail events and compare tail spillovers, credit losses and an
# equal-weight portfolio's expected shortfall with the known data-generating process (oracle)
# and a held-out draw. The example is offline and runs in seconds.
#
# Run:  python examples/factor_stress/factor_stress.py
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
FACTORS = ("Equity", "Credit", "Rates", "Commodities", "EM FX")
ANNUAL_VOL = np.array([0.16, 0.07, 0.05, 0.18, 0.10])
DAILY_VOL = ANNUAL_VOL / np.sqrt(252.0)
CALM_LOAD = np.array([0.60, 0.50, -0.35, 0.42, 0.45])
RATES_LOAD = np.array([0.0, 0.0, 0.65, 0.0, 0.0])
CALM_IDIO = np.sqrt(1.0 - CALM_LOAD**2 - RATES_LOAD**2)
CRISIS_LOAD = np.array([0.95, 0.90, -0.45, 0.80, 0.82])
CRISIS_IDIO = np.array([0.45, 0.50, 0.65, 0.55, 0.55])
CRISIS_PROB = 0.12
CRISIS_SHIFT = 1.5


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=4000, help="training and test observations each")
    p.add_argument("--nsim", type=int, default=200_000, help="conditional copula draws per model")
    p.add_argument("--n-oracle", type=int, default=1_000_000, help="draws from the true DGP")
    p.add_argument("--seed", type=int, default=1, help="base random seed")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


# %% [markdown]
# ## Synthetic market
#
# Returns are in decimal daily units (annualised vol divided by sqrt(252)). In the calm regime
# the global growth factor and the rates factor are independent standard normals, with
# idiosyncratic shocks scaled so each factor has unit variance. In the stress regime a common
# shock `t_4 / sqrt(2) - 1.5` (unit variance, shifted down) drives all risk assets, while Rates
# loads negatively as a flight-to-quality hedge. Idiosyncratic volatility is smaller in stress,
# so cross-correlations rise exactly when the common shock is bad.


# %%
def simulate_market(n: int, seed: int) -> np.ndarray:
    """Draw n daily returns of the five factors from the two-regime DGP."""
    rng = np.random.default_rng(seed)
    stress = rng.random(n) < CRISIS_PROB
    z = np.empty((n, len(FACTORS)))

    calm = ~stress
    n_calm = int(calm.sum())
    growth = rng.standard_normal(n_calm)
    rates = rng.standard_normal(n_calm)
    z[calm] = (
        growth[:, None] * CALM_LOAD
        + rates[:, None] * RATES_LOAD
        + rng.standard_normal((n_calm, len(FACTORS))) * CALM_IDIO
    )

    n_stress = int(stress.sum())
    common = rng.standard_t(4, size=(n_stress, 1)) / np.sqrt(2.0) - CRISIS_SHIFT
    z[stress] = common * CRISIS_LOAD + rng.standard_normal((n_stress, len(FACTORS))) * CRISIS_IDIO
    return z * DAILY_VOL


# %% [markdown]
# ## Dependence models
#
# The Gaussian copula is fitted by the correlation matrix of normal scores. The atomvine model
# is an ATOMS8 R-vine with structure chosen by default Dissmann selection and AIC on each edge.
# The oracle maps ranks from a large draw of the true DGP through the same training margins.


# %%
def gaussian_corr(u: np.ndarray) -> np.ndarray:
    return np.corrcoef(norm.ppf(u), rowvar=False)


def gaussian_logpdf(u: np.ndarray, corr: np.ndarray) -> np.ndarray:
    y = norm.ppf(u)
    _, logdet = np.linalg.slogdet(corr)
    inv = np.linalg.inv(corr)
    quad = np.einsum("ij,jk,ik->i", y, inv, y)
    return -0.5 * (logdet + quad - np.sum(y**2, axis=1))


def gaussian_simulate(corr: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(np.zeros(len(corr)), corr, size=n)
    return norm.cdf(draws)


def map_to_returns(u: np.ndarray, sorted_returns: np.ndarray) -> np.ndarray:
    """Map uniforms through the training empirical marginal quantiles."""
    out = np.empty_like(u)
    n = sorted_returns.shape[0]
    for j in range(u.shape[1]):
        idx = np.minimum((u[:, j] * n).astype(int), n - 1)
        out[:, j] = sorted_returns[idx, j]
    return out


# %% [markdown]
# ## Stress metrics
#
# For each scenario we keep the copula draws satisfying the event and map them to returns:
#
# - `P(Credit in worst 5%)`: conditional probability that Credit is in its unconditional
#   worst 5% bucket;
# - `Credit median` and `Credit 5% ES`: median conditional Credit return and the mean of its
#   worst 5% conditional outcomes;
# - `Portfolio 5% ES`: expected shortfall of the equal-weight portfolio in the scenario;
# - `breach`: probability that the portfolio falls below its unconditional 5% VaR, estimated
#   on the training sample. Unconditionally this is 5% by construction.


# %%
def risk_metrics(returns: np.ndarray, p_credit_tail: float, base_var: float) -> dict:
    credit = returns[:, 1]
    portfolio = returns.mean(axis=1)
    q_credit = np.quantile(credit, 0.05)
    q_portfolio = np.quantile(portfolio, 0.05)
    return {
        "n": len(returns),
        "p_credit_tail": p_credit_tail,
        "credit_median": float(np.median(credit)),
        "credit_es": float(credit[credit <= q_credit].mean()),
        "portfolio_es": float(portfolio[portfolio <= q_portfolio].mean()),
        "p_portfolio_breach": float(np.mean(portfolio <= base_var)),
    }


def factor_tail_table(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median return and 5% expected shortfall of each factor, in percent."""
    med = 100.0 * np.median(returns, axis=0)
    q05 = np.quantile(returns, 0.05, axis=0)
    es = np.empty(returns.shape[1])
    for j in range(returns.shape[1]):
        es[j] = 100.0 * returns[returns[:, j] <= q05[j], j].mean()
    return med, es


# %% [markdown]
# ## Run all models and scenarios


# %%
def evaluate(args):
    x_train = simulate_market(args.n, args.seed)
    x_test = simulate_market(args.n, args.seed + 1)
    u_train = av.to_pseudo_obs(x_train)
    u_test = av.to_pseudo_obs(x_test)

    t0 = time.perf_counter()
    vine = av.Vinecop.from_data(u_train)
    fit_seconds = time.perf_counter() - t0
    corr = gaussian_corr(u_train)

    ll_gauss = gaussian_logpdf(u_test, corr)
    ll_vine = vine.logpdf(u_test)
    diff = ll_vine - ll_gauss
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))

    t0 = time.perf_counter()
    sims = {"Gaussian": gaussian_simulate(corr, args.nsim, args.seed + 10)}
    sims["atomvine"] = vine.simulate(args.nsim, seeds=[args.seed + 10])
    sim_seconds = time.perf_counter() - t0
    sims["Oracle"] = av.to_pseudo_obs(simulate_market(args.n_oracle, args.seed + 98))

    sorted_train = np.sort(x_train, axis=0)
    base_var = float(np.quantile(x_train.mean(axis=1), 0.05))

    scenarios = (
        ("Equity crash (worst 5%)", lambda u: u[:, 0] <= 0.05),
        ("Severe equity crash (worst 1%)", lambda u: u[:, 0] <= 0.01),
        ("Equity rally (best 5%)", lambda u: u[:, 0] >= 0.95),
        ("Rates sell-off (worst 5%)", lambda u: u[:, 2] <= 0.05),
    )
    results = {}
    crash_credit = {}
    crash_label = scenarios[0][0]
    for label, event in scenarios:
        rows = {}
        for name, u in sims.items():
            selected = u[event(u)]
            returns = map_to_returns(selected, sorted_train)
            p_tail = float(np.mean(selected[:, 1] <= 0.05))
            rows[name] = risk_metrics(returns, p_tail, base_var)
            if label == crash_label:
                crash_credit[name] = returns[:, 1]
        mask = event(u_test)
        p_tail = float(np.mean(u_test[mask, 1] <= 0.05))
        rows["Test"] = risk_metrics(x_test[mask], p_tail, base_var)
        if label == crash_label:
            crash_credit["Test"] = x_test[mask, 1]
        results[label] = rows

    crash_event = scenarios[0][1]
    factor_med = {}
    factor_es = {}
    for name, u in sims.items():
        returns = map_to_returns(u[crash_event(u)], sorted_train)
        factor_med[name], factor_es[name] = factor_tail_table(returns)
    factor_med["Test"], factor_es["Test"] = factor_tail_table(x_test[crash_event(u_test)])

    return {
        "fit_seconds": fit_seconds,
        "sim_seconds": sim_seconds,
        "npars": vine.npars,
        "matrix": vine.matrix,
        "loglik": {
            "gaussian": float(ll_gauss.mean()),
            "atomvine": float(ll_vine.mean()),
            "diff": float(diff.mean()),
            "se": se,
        },
        "scenarios": results,
        "crash_credit": crash_credit,
        "factor_med": factor_med,
        "factor_es": factor_es,
    }


def print_results(res):
    print(
        f"atomvine fit {res['fit_seconds']:.2f} s, {res['npars']} parameters; "
        f"draws took {res['sim_seconds']:.2f} s"
    )
    print(f"R-vine matrix:\n{res['matrix']}")
    ll = res["loglik"]
    print(
        f"held-out copula loglik/n: Gaussian {ll['gaussian']:.4f}, "
        f"atomvine {ll['atomvine']:.4f}, difference {ll['diff']:+.4f} "
        f"(95% CI {ll['diff'] - 1.96 * ll['se']:+.4f} to {ll['diff'] + 1.96 * ll['se']:+.4f})"
    )
    for label, rows in res["scenarios"].items():
        print(f"\n{label}")
        print(
            f"  {'model':10s} {'n':>6s} {'P(CR<=5%)':>9s} {'CR med':>8s}"
            f" {'CR ES5':>8s} {'Port ES5':>9s} {'breach':>7s}"
        )
        for name in ("Gaussian", "atomvine", "Oracle", "Test"):
            m = rows[name]
            print(
                f"  {name:10s} {m['n']:6d} {m['p_credit_tail']:9.3f}"
                f" {100 * m['credit_median']:+8.2f} {100 * m['credit_es']:+8.2f}"
                f" {100 * m['portfolio_es']:+9.2f} {m['p_portfolio_breach']:7.3f}"
            )
    print("\nFactor responses in Equity crash (worst 5%): median / 5% ES, %")
    print(
        f"  {'factor':12s} "
        + " ".join(f"{name:>17s}" for name in ("Gaussian", "atomvine", "Oracle", "Test"))
    )
    for j, factor in enumerate(FACTORS):
        cells = [
            f"{res['factor_med'][name][j]:+6.2f} / {res['factor_es'][name][j]:+6.2f}"
            for name in ("Gaussian", "atomvine", "Oracle", "Test")
        ]
        print(f"  {factor:12s} " + " ".join(f"{cell:>17s}" for cell in cells))


# %% [markdown]
# ## Figure


# %%
def plot_results(res, out_path: Path):
    import matplotlib.pyplot as plt

    try:
        import scienceplots  # noqa: F401

        plt.style.use(["science", "no-latex"])
    except ImportError:
        pass

    colors = {
        "Gaussian": "#D55E00",
        "atomvine": "#0072B2",
        "Oracle": "0.25",
        "Test": "0.55",
    }
    labels = {
        "Gaussian": "Gaussian copula",
        "atomvine": "atomvine (ATOMS8)",
        "Oracle": "true DGP (oracle)",
        "Test": "held-out data",
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))

    ax = axes[0]
    for name in ("Oracle", "Gaussian", "atomvine", "Test"):
        values = np.sort(res["crash_credit"][name]) * 100.0
        y = np.arange(1, len(values) + 1) / len(values)
        style = ":" if name == "Test" else "--" if name == "Oracle" else "-"
        ax.step(values, y, where="post", color=colors[name], ls=style, lw=1.4, label=labels[name])
    ax.set_xlim(-4.5, 1.8)
    ax.set_xlabel("Credit daily return (%)")
    ax.set_ylabel("conditional CDF")
    ax.set_title("(a) Credit after equity crash")
    ax.axhline(0.05, color="0.75", lw=0.6, ls=":")
    ax.legend(fontsize=5.5, loc="upper left", frameon=False)

    scenarios = list(res["scenarios"])
    short = ["EQ crash\n5%", "EQ crash\n1%", "EQ rally\n5%", "Rates\nworst 5%"]
    x = np.arange(len(scenarios))
    width = 0.26
    for k, name in enumerate(("Gaussian", "atomvine", "Oracle")):
        offset = x + (k - 1) * width
        spill = [res["scenarios"][s][name]["p_credit_tail"] for s in scenarios]
        loss = [100.0 * res["scenarios"][s][name]["portfolio_es"] for s in scenarios]
        axes[1].bar(offset, spill, width, color=colors[name], edgecolor="none")
        axes[2].bar(offset, loss, width, color=colors[name], edgecolor="none")
    axes[1].set_xticks(x, short, fontsize=6.5)
    axes[1].set_ylabel("P(Credit in worst 5% | event)")
    axes[1].set_title("(b) Tail spillover")
    axes[1].set_ylim(0, 1.0)
    axes[2].set_xticks(x, short, fontsize=6.5)
    axes[2].set_ylabel("Portfolio 5% ES (%)")
    axes[2].set_title("(c) Stress loss")
    axes[2].axhline(0, color="0.7", lw=0.6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    print(f"\nwrote {out_path.relative_to(HERE.parent.parent)}")


def main(argv=None):
    args = parse_args(argv)
    res = evaluate(args)
    print_results(res)
    if not args.no_plot:
        try:
            plot_results(res, HERE / "factor_stress.png")
        except ImportError:
            print("matplotlib not installed; skipping figure")
    return res


if __name__ == "__main__":
    main()
