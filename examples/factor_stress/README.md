# Factor stress testing: vine vs Gaussian copula

[`factor_stress.py`](factor_stress.py) asks how differently a Gaussian copula and an atomvine
vine price a factor crash. A Gaussian copula confines dependence to one correlation matrix on
normal scores, so its conditional tails are symmetric. A vine with ATOMS8 pair copulas can
represent nonlinear and asymmetric tail dependence. On a synthetic five-factor market with a
hidden stress regime, the Gaussian model misses the crash spillover and understates portfolio
tail losses, while the vine tracks the known data-generating process much more closely.

![Conditional credit distribution, tail spillover and portfolio stress losses](factor_stress.png)

### Market model

The data are simulated, not market data, so the example runs offline and the truth is known.
There are five daily factors: Equity, Credit, Rates (government bonds), Commodities and EM FX.
Each day is in a hidden **stress regime** with probability 12%; the other 88% are calm. Calm
days draw a global growth factor and an independent rates factor from standard normals, plus
idiosyncratic normal shocks scaled so each factor has unit variance. Stress days draw a common
Student-t(4) shock with unit variance shifted down by 1.5, with the higher loadings below and
lower idiosyncratic volatility, so the factors fall together when the common shock is bad. The
negative Rates loading is a flight-to-quality hedge.

Factor returns are `z * annual_vol / sqrt(252)` (decimal daily returns, zero drift):

| Factor | Annual vol | Calm growth load | Calm rates load | Calm idio | Stress common load | Stress idio |
| --- | --- | --- | --- | --- | --- | --- |
| Equity | 16% | 0.60 | 0 | 0.80 | 0.95 | 0.45 |
| Credit | 7% | 0.50 | 0 | 0.87 | 0.90 | 0.50 |
| Rates | 5% | −0.35 | 0.65 | 0.67 | −0.45 | 0.65 |
| Commodities | 18% | 0.42 | 0 | 0.91 | 0.80 | 0.55 |
| EM FX | 10% | 0.45 | 0 | 0.89 | 0.82 | 0.55 |

The regime is unobserved by the models. It generates asymmetric, heavy-tailed joint downside
dependence, including tail dependence that the Gaussian copula cannot represent.

### Method

- **Samples.** 4,000 training draws and 4,000 held-out test draws (default seeds 1 and 2).
- **Copulas.** Gaussian copula fitted by the correlation matrix of normal scores; atomvine
  ATOMS8 R-vine fitted with `Vinecop.from_data` (Dissmann structure selection, default
  controls). Both see the same training pseudo-observations. For stress metrics, draws from
  each copula are mapped through the shared empirical training margins, so only dependence
  differs. The R-vine keeps all 10 edges (520 parameters).
- **Scenarios.** Condition on a tail event in the model's own uniform draw:
  Equity crash (worst 5%), severe Equity crash (worst 1%), Equity rally (best 5%) as a symmetry
  check, and a Rates sell-off (worst 5%) as a second factor shock.
- **Conditional draws.** 200,000 draws from each fitted copula with the same seed, filtered to
  the scenario. For comparison:
  - **Oracle:** 1,000,000 draws from the true DGP, ranked and mapped through the same training
    margins (isolates copula error);
  - **Test:** the actual held-out return draw, conditioned on the scenario (200 days for the
    5% scenarios, 40 for the severe crash).
- **Metrics.** `P(CR ≤ 5%)` is the conditional probability that Credit lands in its worst 5%
  bucket. `CR median` and `CR ES5` are the conditional median Credit return and the mean of its
  worst 5% conditional outcomes, in daily percent. `Port ES5` is the 5% expected shortfall of an
  equal-weight portfolio of the five factors, in daily percent. `Breach` is the probability
  that the portfolio falls below its unconditional 5% VaR (about −0.99% per day on the training
  sample; 5% unconditionally).

Conditional draw counts per simulated model are about 10,000 (crash 5%), 2,000 (crash 1%),
10,000 (rally) and 10,000 (Rates sell-off); the oracle gets five times as many.

### Results

Held-out copula log-likelihood per observation on the 4,000 test draws:

| Model | Log-likelihood / n |
| --- | --- |
| Gaussian copula | 0.4433 |
| atomvine (ATOMS8) | **0.4876** |
| Difference (paired per-day 95% CI) | **+0.0443** [+0.0287, +0.0599] |

Stress metrics (daily percent except the two probabilities):

| Scenario | Model | P(CR ≤ 5%) | CR median | CR ES5 | Port ES5 | Breach |
| --- | --- | --- | --- | --- | --- | --- |
| Equity crash, worst 5% | Gaussian | 0.221 | −0.52 | −1.71 | −1.93 | 0.454 |
| | atomvine | 0.464 | −0.82 | −2.03 | −2.53 | 0.638 |
| | Oracle | 0.402 | −0.75 | −2.01 | −2.58 | 0.613 |
| | Test (200 days) | 0.495 | −0.87 | −1.78 | −2.39 | 0.615 |
| Severe Equity crash, worst 1% | Gaussian | 0.334 | −0.67 | −2.01 | −2.37 | 0.793 |
| | atomvine | 0.797 | −1.27 | −2.94 | −3.51 | 0.948 |
| | Oracle | 0.739 | −1.21 | −2.78 | −3.79 | 0.901 |
| | Test (40 days) | 0.825 | −1.28 | −2.09 | −2.79 | 0.900 |
| Equity rally, best 5% | Gaussian | 0.002 | +0.38 | −0.51 | +0.05 | 0.000 |
| | atomvine | 0.003 | +0.29 | −0.60 | −0.02 | 0.000 |
| | Oracle | 0.004 | +0.28 | −0.60 | −0.02 | 0.000 |
| | Test (200 days) | 0.010 | +0.23 | −0.74 | −0.01 | 0.000 |
| Rates sell-off, worst 5% | Gaussian | 0.010 | +0.22 | −0.75 | −0.84 | 0.009 |
| | atomvine | 0.012 | +0.20 | −0.80 | −0.83 | 0.008 |
| | Oracle | 0.009 | +0.16 | −0.74 | −0.77 | 0.005 |
| | Test (200 days) | 0.005 | +0.14 | −0.64 | −0.78 | 0.000 |

Factor responses after the Equity crash (median / 5% expected shortfall, daily percent):

| Factor | Gaussian | atomvine | Oracle | Test |
| --- | --- | --- | --- | --- |
| Equity | −2.45 / −4.67 | −2.45 / −4.61 | −2.45 / −4.65 | −2.49 / −4.31 |
| Credit | −0.52 / −1.71 | −0.82 / −2.03 | −0.75 / −2.01 | −0.87 / −1.78 |
| Rates | +0.25 / −0.39 | +0.32 / −0.35 | +0.29 / −0.36 | +0.31 / −0.31 |
| Commodities | −1.22 / −4.02 | −1.80 / −4.70 | −1.74 / −4.84 | −1.81 / −4.48 |
| EM FX | −0.69 / −2.20 | −1.10 / −2.54 | −1.02 / −2.55 | −1.05 / −2.44 |

- **The Gaussian copula understates crash spillovers.** After the worst 5% of Equity days, it
  puts the chance of Credit landing in its own worst 5% at 22%, against 40% in the true DGP and
  46% for the vine (50% in the held-out test draw). After the worst 1%, it is 33% against 74%
  oracle, 80% vine and 83% test.
- **Economic losses are larger under the vine.** After an Equity crash, the Gaussian copula
  gives a Credit median of −0.52% and 5% ES of −1.71%, versus −0.75% / −2.01% oracle and
  −0.82% / −2.03% vine. For the equal-weight portfolio, the 5% ES is −1.93% under Gaussian
  against −2.58% oracle and −2.53% vine; after the severe 1% crash it is −2.37% against −3.79%
  oracle and −3.51% vine. The Gaussian model understates portfolio tail loss by 24–37% here.
- **Stress breaches are much more likely than the unconditional 5%.** Conditional on an Equity
  crash, the probability of breaching the unconditional 5% VaR is 45% under Gaussian versus
  61% oracle, 64% vine and 62% test; after a severe crash it is 79% versus 90–95%. The vine
  slightly overshoots the 5%-crash spillover probability and sits somewhat below the oracle on
  severe-crash portfolio ES, but is much closer than Gaussian on both.
- **The effect is asymmetric.** In the Equity rally scenario both models are close to the
  oracle: tail spillover is below 1%, and conditional Credit medians are +0.29% (vine) and
  +0.38% (Gaussian) against +0.28% oracle. The Gaussian copula's symmetry shows up in the crash
  tail, not as a large error after rallies.
- **Not every factor shock needs a vine.** After a Rates sell-off, Gaussian and vine agree
  closely and both are near the oracle and test: conditioning on weak bonds mostly selects calm,
  risk-on days in this DGP, where the dependence is nearly linear.
- **Credit, Commodities and EM FX all show the same gap.** The Gaussian model halves the
  conditional median fall in Commodities and EM FX (−1.22% vs −1.80% vine and −0.69% vs −1.10%
  vine after an Equity crash), while Rates behaves as a flight-to-quality hedge in both.

### Limits

- **Synthetic by design.** The DGP is a stylised regime-switching factor model built to
  exhibit nonlinear and tail dependence; it is not calibrated to market data. The numbers show
  how and why the two copulas can disagree, not a forecast of any real market.
- **Vine structure is still unconditional.** The true dependence changes with the hidden
  regime. ATOMS8 pair copulas capture much of the pairwise tail dependence, but the vine keeps
  the simplifying assumption and cannot represent the full regime mixture. This shows up in
  the modest overshoot of the 5%-crash spillover probability.
- **Finite sample and simulation noise.** There are 4,000 training days, about 480 of them in
  stress; the empirical 5% and 1% thresholds and the vine's tail parameters are uncertain. The
  1% crash leaves about 2,000 conditional draws per model, and Credit/portfolio 5% ES within
  that event is summarised from roughly 100 draws, so those entries are noisy. The held-out
  test draw has only 40 severe-crash days. No bootstrap intervals are reported for the stress
  metrics; the log-likelihood interval is a paired per-day standard error under i.i.d. draws.
- **Oracle margin mapping.** The oracle ranks a large true-DGP draw and maps it through the
  training empirical margins, which isolates copula error from margin noise. The held-out test
  rows instead use actual returns from the test draw, so small differences between those rows
  include margin sampling variation. Margins themselves are treated as known and are not
  stressed.
- **One seed, one sample, one pair of models.** No seed sweep or model uncertainty; the
  Gaussian copula is the simple normal-score correlation benchmark, and the vine uses one
  family (ATOMS8) with default penalised fitting.

### Run

```bash
pip install atomvine scipy matplotlib SciencePlots
python examples/factor_stress/factor_stress.py
python examples/factor_stress/factor_stress.py --no-plot
```

The script is offline, needs no data files and runs in about 5 seconds once Python and
matplotlib caches are warm (the first run may build the matplotlib font cache). It prints the
tables above and writes [`factor_stress.png`](factor_stress.png). Useful options: `--n` (sample
size), `--nsim` (copula draws), `--n-oracle`, `--seed`, `--no-plot`.
