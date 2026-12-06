# Finance examples

## Does credit spread out more after an equity crash than after a rally?

[`equity_credit_stress.py`](equity_credit_stress.py) asks whether the high-yield credit factor
is more dispersed after a sharp equity sell-off than after an equally large rally. Thanks to
Artur Sepp for suggesting the factor pair.

- **Equity:** returns of URTH (MSCI World).
- **Credit:** HYG returns minus LQD returns (high yield over investment grade).
- **Data:** adjusted closes from Yahoo Finance, 2012 to December 2026 (weekly from July 2012 after the volatility warm-up). Each series is
  divided by its EWMA volatility forecast (λ = 0.94), so the copula sees dependence rather than
  volatility regimes.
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
- **Speed:** each bootstrap refits every model. On a laptop, 500 resamples took about 70 s for
  the pair copula and 140–180 s for the three-variable vine.

### Limits

- About 750 weekly observations is a small sample for tail questions. The 10% buckets hold about
  75 weeks each, so the intervals are wide.
- The EWMA filter is the simplest volatility model. A GARCH filter with leverage might absorb
  part of the asymmetry into the margins.
- ATOMS8 applies a small-sample penalty that can understate strong tails, so the atomvine numbers
  lean conservative.

### Run

```bash
pip install atomvine yfinance pandas scipy matplotlib
python examples/finance/equity_credit_stress.py                       # weekly, about 3 minutes
python examples/finance/equity_credit_stress.py --freq daily --block 20
python examples/finance/equity_credit_stress.py --boot 0              # point estimates and figure only
```

Prices are downloaded once and cached in `examples/finance/data/`, which git ignores. They are
not redistributed with atomvine.
