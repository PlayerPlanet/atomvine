# Finance examples

## Does credit spread out more after an equity crash than after a rally?

[`equity_credit_stress.py`](equity_credit_stress.py) asks whether the high-yield credit factor
is more dispersed after a sharp equity sell-off than after an equally large rally. Thanks to
Artur Sepp for suggesting the factor pair.

- **Equity:** returns of URTH (MSCI World).
- **Credit:** HYG returns minus LQD returns (high yield over investment grade).
- **Data:** adjusted closes from Yahoo Finance, 2012 to December 2026 (weekly from July 2012 after the volatility warm-up). Each series is
  divided by its EWMA volatility forecast (λ = 0.94), so the copula sees dependence rather than
  volatility regimes. `--filter gjr` uses a GJR-GARCH(1,1) filter instead (see below).
- **Question:** take the periods with the worst 10% and the best 10% of equity returns. How wide
  is the 5–95% band of the credit factor in each case, in the same period and in the next one?

Three dependence models share the same credit distribution and differ only in the copula:

- **data:** the empirical buckets.
- **Gaussian copula:** what a fixed-covariance stress test assumes.
- **atomvine:** an ATOMS8 pair copula for the same period, and a three-variable vine (equity,
  credit, next-period credit) for the next one.

![Credit bands after the worst and best equity weeks](equity_credit_stress_weekly.png)

### Results

The table gives the width of the credit band after crashes minus its width after rallies, in
units of credit volatility, with 95% intervals from 500 moving-block bootstrap resamples. Every
model is refitted on every resample.

| | Weekly, same week | Weekly, next week | Daily, same day | Daily, next day |
| --- | --- | --- | --- | --- |
| data | **+1.41** [+0.26, +2.58] | +0.25 [−0.61, +1.44] | **+0.92** [+0.33, +1.59] | **+0.92** [+0.30, +1.61] |
| Gaussian copula | +0.57 [−0.19, +1.30] | −0.08 [−0.37, +0.25] | +0.43 [+0.11, +0.72] | −0.03 [−0.27, +0.10] |
| atomvine | **+1.22** [+0.16, +2.49] | +0.75 [−0.05, +1.38] | **+1.22** [+0.63, +1.61] | **+0.70** [+0.25, +1.25] |

Weekly: 751 weeks, block length 8. Daily: 3,719 days, block length 20.

- **Same period:** after crashes, the credit band is wider and shifted down. Part of this comes
  from the credit factor's own skew, which is why the Gaussian copula shows a small positive gap
  too. The data show two to three times that gap, and atomvine reproduces it. A fixed-covariance
  stress test understates how wide the credit downside gets in a sell-off.
- **Next period:** on daily data, the band stays wider the day after a crash (data +0.92,
  atomvine +0.70), while the Gaussian copula has no gap at all. On weekly data the gap is not
  distinguishable from zero, and the median credit return after a crash week is slightly
  positive, a rebound.
- **Paired gap:** each resample gives all three statistics on the same rows, so the difference
  data − model has its own interval (table below).
- **Speed:** each bootstrap refits every model. On a laptop, 500 resamples took about 70 s for
  the pair copula and 140–180 s for the three-variable vine.

### GJR-GARCH filter and paired gaps

Following a suggestion from Artur Sepp, `--filter gjr` replaces EWMA by a GJR-GARCH(1,1) with a
constant mean, fitted to each series by Gaussian quasi-maximum likelihood. Its leverage term
γ lets volatility rise more after a fall, which could absorb part of the asymmetry. Fitted
leverage is large (equity γ = 0.43 weekly, 0.18 daily; credit γ = 0.26 weekly, 0.13 daily).
Like EWMA, the filter is fitted once on the full sample; the bootstrap does not refit it.

Band-width gap (crash minus rally), then the paired gap data − Gaussian copula, with 95%
percentile intervals and the share of resamples where data − Gaussian > 0:

| | filter | data | Gaussian copula | atomvine | data − Gaussian | share > 0 |
| --- | --- | --- | --- | --- | --- | --- |
| Weekly, same week | EWMA | +1.41 [+0.26, +2.58] | +0.57 [−0.19, +1.30] | +1.22 [+0.16, +2.49] | +0.84 [−0.01, +1.87] | 97% |
| | GJR | +1.45 [−0.15, +2.04] | +0.25 [−0.13, +1.27] | +1.32 [+0.08, +1.87] | +1.19 [−0.27, +1.74] | 93% |
| Weekly, next week | EWMA | +0.25 [−0.61, +1.44] | −0.08 [−0.37, +0.25] | +0.75 [−0.05, +1.38] | +0.33 [−0.58, +1.52] | 78% |
| | GJR | −0.02 [−0.84, +0.88] | −0.26 [−0.37, +0.24] | +0.01 [−0.24, +0.45] | +0.24 [−0.78, +1.01] | 58% |
| Daily, same day | EWMA | +0.92 [+0.33, +1.59] | +0.43 [+0.11, +0.72] | +1.22 [+0.63, +1.61] | +0.49 [+0.00, +1.24] | 98% |
| | GJR | +1.10 [+0.39, +1.49] | +0.48 [+0.14, +0.62] | +1.04 [+0.60, +1.49] | +0.62 [+0.08, +1.10] | 99% |
| Daily, next day | EWMA | +0.92 [+0.30, +1.61] | −0.03 [−0.27, +0.10] | +0.70 [+0.25, +1.25] | **+0.95 [+0.36, +1.70]** | 100% |
| | GJR | **+0.57 [+0.22, +0.94]** | +0.01 [−0.14, +0.15] | −0.02 [−0.09, +0.78] | **+0.56 [+0.19, +0.95]** | 100% |

- **The next-day effect survives GJR filtering**, at about 60% of its EWMA size: +0.57 in the
  data against none in the Gaussian copula, and the paired gap excludes zero.
- **Same period:** the paired data − Gaussian gap excludes zero on daily data under GJR and sits
  on the edge of zero under EWMA. On weekly data it is positive in 93–97% of resamples, but the
  interval touches zero.
- **Weekly next week:** nothing under either filter.
- **atomvine, daily next day under GJR:** the point fit shows no gap (−0.02) while the resamples
  range up to +0.78. The vine's family selection on this weak conditional effect is unstable;
  data − atomvine is +0.59 [−0.20, +0.72]. Under GJR the weekly percentile intervals also sit
  off-centre around the point estimates, a sign of a skewed bootstrap distribution with this few
  tail weeks.

![Credit bands after the worst and best equity days, GJR-GARCH filter](equity_credit_stress_daily_gjr.png)

### Limits

- About 750 weekly observations is a small sample for tail questions. The 10% buckets hold about
  75 weeks each, so the intervals are wide.
- Both filters are fitted once on the full sample (look-ahead in the parameters, not in the
  forecasts), and the bootstrap holds them fixed, so the intervals ignore filter uncertainty.
- ATOMS8 applies a small-sample penalty that can understate strong tails, so the atomvine numbers
  lean conservative.

### Run

```bash
pip install atomvine yfinance pandas scipy matplotlib
python examples/finance/equity_credit_stress.py                       # weekly, about 3 minutes
python examples/finance/equity_credit_stress.py --freq daily --block 20
python examples/finance/equity_credit_stress.py --filter gjr          # GJR-GARCH filter
python examples/finance/equity_credit_stress.py --boot 0              # point estimates and figure only
```

Prices are downloaded once and cached in `examples/finance/data/`, which git ignores. They are
not redistributed with atomvine. Figures for the GJR filter are written with a `_gjr` suffix.
