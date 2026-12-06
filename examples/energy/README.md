# Energy examples

## Can you refit a whole vine at every half-hour? GB regional net demand, 2018

[`gb_net_demand.py`](gb_net_demand.py) forecasts half-hourly electricity net demand jointly for
five regions of Great Britain, one step ahead, over 2018. It follows the application in

> C. J. Schulz, C. Hanck, S. Hirsch and F. Ziel (2026), *Online Conditional Vine Copulas:
> Forecasting Electricity Demand*, [arXiv:2610.23119](https://arxiv.org/abs/2610.23119).

That paper argues that batch re-estimation of vine copulas is too slow for large-scale
forecasting, and proposes an online update that takes about two seconds per step for its
conditional vine. The batch benchmark it revisits (Gioia et al., 2025) is refitted twelve times a
year. This example asks the simpler question: if a vine fit is cheap, can you refit the whole
vine from scratch, structure selection included, at every one of the 15,936 half-hourly steps of
2018, on all data seen so far? How long does each refit take, and how do the forecasts compare
with a Gaussian copula and with independence?

### Data

- **Source:** the replication package of M. Gioia and M. Fasiolo, Zenodo,
  [doi:10.5281/zenodo.13330081](https://doi.org/10.5281/zenodo.13330081), licensed CC-BY-4.0.
  The example reads one file from it, `Packages_and_data/GSPGroup_NetD_final.RData`, with
  half-hourly net demand (demand net of embedded generation) for the 14 GSP groups from
  17 January 2014 to 31 December 2018, plus weather forecast and calendar covariates. 2018 has
  15,936 half-hours, the paper's 15,936 test steps.
- **Not redistributed:** download the package, unzip it into a new empty folder, and either copy
  `GSPGroup_NetD_final.RData` to `examples/energy/data/` (git ignores that folder) or pass its
  path with `--data`. Only the data file is used; no code from the package is run.
- **Reading it:** the file holds an R list of data tables, which pyreadr cannot read.
  [`rdata_lite.py`](rdata_lite.py) is a small pure-Python reader for R's serialisation format
  that decodes vectors and lists only and evaluates nothing.

Regions, north to south, as in Figure 4 of the paper (the paper's text does not list the
grouping; it is read off the coloured map in that figure):

| Region | GSP groups |
| --- | --- |
| 1 Scotland | N South Scotland, P North Scotland |
| 2 Northern | F North East England, G North West England, M Yorkshire, D Merseyside & North Wales |
| 3 Midlands | K South Wales, E West Midlands, B East Midlands, A East England |
| 4 London | C London |
| 5 Southern | J South East England, H Southern England, L South West England |

Net demand and the solar proxy are summed over a region's GSP groups; temperature, rain and wind
speed are averaged; calendar variables come from one GSP group per region (Table 7 of the paper).

### Method

**Margins.** One Gaussian location-scale regression per region, shared by every dependence model.
The mean is a ridge regression (tiny penalty) on trend, net demand 24 hours earlier, day type
(weekdays and bank holidays), school holidays, time-of-day Fourier terms (also interacted with
off-days and school holidays), day-of-year Fourier terms, the N2EX price, polynomial temperature
and 48-hour smoothed temperature terms, rain, the solar proxy, 10 m wind speed, and embedded wind
capacity times a cubic in 100 m wind speed. The log variance is a regression of log squared
residuals on time of day, off-days, season, temperature, wind and solar. Both are refitted at the
start of each test month on all earlier data, as in the paper's "repeated batch" scheme.

**Dependence.** The copula data are `u = Phi((y - mu) / sigma)` (equation 11 of the paper),
in-sample for completed months and out-of-sample within the current month. Five models:

| Model | Refit |
| --- | --- |
| independence | none |
| Gaussian copula (correlation of normal scores) | monthly, and at every step |
| atomvine `Vinecop.from_data`, default controls | monthly, and at every step |

Every refit uses all observations seen so far, from January 2014 on: about 67,000 half-hours at
the start of 2018 and 83,000 at the end. The atomvine fit is from scratch each time: Dissmann
structure selection over all pairs, an ATOMS8 pair copula on every edge, AIC choice against
independence. It runs on all 10 threads.

**Scores.** One-step-ahead predictive distributions from 1,000 draws per step (copula draws
pushed through the Gaussian margins), in GW: energy score (ES), variogram score with p = 0.5
(VS, unit weights, each region pair once), Dawid-Sebastiani score (DSS, from the mean and
covariance of the draws) and log score (LS, exact). Lower is better. Differences are against the
Gaussian copula refitted every step, with 95% Diebold-Mariano intervals using a Newey-West
variance with 48 lags (one day), as in the paper.

### How this differs from the paper

| | Schulz et al. (2026) | This example |
| --- | --- | --- |
| Data, regions, test period | GB net demand, 5 regions, 2018, 15,936 steps | same |
| Margins | Gaussian GAMLSS-type, spline bases, ridge, updated online or monthly | Gaussian location-scale, polynomial and Fourier terms, refitted monthly only |
| Vine structure | fixed north-to-south D-vine | selected afresh at every refit (R-vine) |
| Pair copulas | Gaussian, Clayton, Gumbel and rotations, chosen by AIC | ATOMS8 (one flexible family with tail atoms), or independence by AIC |
| Covariates in the copula | weather spreads, day of week, time of day in tree 1 (CVC) | none: unconditional |
| Update | online coordinate-descent step per observation | full refit from scratch per observation |

The closest counterpart in the paper is its unconditional vine (M+VC). Its conditional vine
(M+CVC), the paper's best model, has no counterpart here: atomvine does not condition pair
copulas on covariates.

### Results

![Refit cost per step and cumulative log score against the Gaussian copula](gb_net_demand.png)

Mean scores over the 15,936 half-hours of 2018 (net demand in GW; lower is better). In brackets:
the mean difference to the Gaussian copula refitted every step, with a 95% Diebold-Mariano
interval.

| Model | ES | VS0.5 | DSS | LS |
| --- | --- | --- | --- | --- |
| independence | 0.2357 (+0.0040 [+0.0037, +0.0044]) | 0.0572 (+0.0010 [+0.0007, +0.0013]) | −15.055 (+1.951 [+1.710, +2.191]) | −2.944 (+0.976 [+0.856, +1.096]) |
| Gaussian, monthly | 0.2317 (+0.0000) | 0.0562 (−0.0000) | −16.994 (+0.012 [+0.010, +0.014]) | −3.913 (+0.006 [+0.005, +0.007]) |
| Gaussian, every step | 0.2317 | 0.0562 | −17.006 | −3.919 |
| atomvine, monthly | 0.2317 (+0.0000 [−0.0001, +0.0002]) | 0.0562 (−0.0000 [−0.0001, +0.0000]) | −16.995 (+0.011 [+0.002, +0.020]) | −3.915 (+0.004 [−0.018, +0.026]) |
| atomvine, every step | 0.2317 (+0.0000 [−0.0001, +0.0002]) | 0.0562 (−0.0000 [−0.0001, +0.0000]) | −17.007 (−0.000 [−0.010, +0.009]) | **−3.949 (−0.030 [−0.053, −0.007])** |

- **Dependence matters:** independence is clearly worse on every score.
- **The Gaussian copula is hard to beat:** on the energy, variogram and Dawid-Sebastiani scores,
  atomvine and the Gaussian copula cannot be told apart, refitted monthly or every step. The paper
  finds the same for its unconditional vine: it selects Gaussian pair copulas almost everywhere.
- **Refitting every step helps atomvine's log score:** atomvine refitted every half-hour has a
  lower log score than the Gaussian copula refitted every half-hour, by 0.030 nats per step. The
  interval excludes zero with 48 lags (one day) and still does with 336 (a week:
  [−0.054, −0.005]) or 1,440 (a month: [−0.056, −0.004]). Refitted only monthly, atomvine has no
  such edge (+0.004 [−0.018, +0.026]); the every-step refit beats the monthly one by
  0.034 ± 0.010 nats. For the Gaussian copula, per-step refitting is worth only 0.006 nats.
- **The gain is uneven:** it comes from January to June and August (−0.03 to −0.08 nats per step
  per month); July and September to December show none, or a small loss. Atomvine wins on 52% of
  individual steps.

#### Timings

On zem, a 10-core Intel Core Ultra 5 225 (the machine behind atomvine's published benchmarks),
atomvine 0.1.0 with AVX2 kernels and 10 threads:

| Refit | refits | median (s) | p95 (s) | max (s) | total (s) |
| --- | --- | --- | --- | --- | --- |
| Gaussian copula, monthly | 12 | 0.0029 | 0.0032 | 0.0033 | 0.03 |
| Gaussian copula, every step | 15,936 | 0.0031 | 0.0034 | 0.013 | 50 |
| atomvine, monthly | 12 | 0.157 | 0.175 | 0.189 | 1.8 |
| atomvine, every step | 15,936 | **0.089** | **0.110** | 0.401 | **1,442 (24 min)** |

Each atomvine refit is a full fit on 67,000 to 83,000 observations: structure selection over all
pairs and every pair copula, from scratch. The whole test loop, including monthly margin refits,
1,000 draws per model per step and scoring of five models, took 2,119 s (35 min, 0.13 s per
step). The first fit of each month, right after the margin refit, is slower (0.16 s); it was not
investigated.

**Compared with the paper (not like for like).** Schulz et al. report (their Table 8) an average
online update of 0.42 s for the unconditional vine (M+VC) and 1.85 s for the conditional vine
(M+CVC) under repeated online updating, and batch refits with family selection of about 30 s
(M+VC) and 190 s (M+CVC). So a full atomvine refit here took about 0.09 s against their 0.42 s
online update for the closest model, and about 300 times less than their M+VC batch refit. These
numbers are **not directly comparable**:

- different hardware (the paper's machine is not stated in the parts read for this example) and
  different software;
- the paper's times are for complete models and may include updating the margins; the atomvine
  times here are for the copula only (margins took 1.4–2.4 s per monthly refit);
- the paper's vine is a fixed D-vine with five parametric families per edge, and its CVC also
  has covariates in tree 1; atomvine selects the structure and fits one flexible family per edge,
  without covariates;
- the paper's online step is an incremental update; here each step is a fresh fit.

What the numbers do support: with atomvine, refitting a five-region vine from scratch at every
half-hour over a year of data costs 24 minutes of compute on a desktop CPU,
so per-step re-estimation is practical in this setting without an online algorithm.

### Limits

- **The margins are simpler than the paper's and not perfectly calibrated.** Out of sample, the
  normal scores `(y - mu) / sigma` have means between −0.17 and +0.27 and standard deviations
  between 1.02 and 1.15 by region (London and Scotland are the worst). Every copula sees the same
  margins, but a flexible copula fitted to `u = Phi(z)` can absorb part of a marginal
  miscalibration, and a per-step refit can follow drift within the month. Part of atomvine's
  log-score gain may come from that rather than from better dependence modelling; this example
  does not separate the two.
- **The gain is small.** 0.03 nats per step on the log score, nothing on the other three scores.
  The scores are dominated by the margins, as the near-identical energy scores show.
- **No covariates in the copula.** The paper's best model (M+CVC) lets tree-1 dependence vary with
  weather spreads, day of week and time of day. atomvine fits unconditional pair copulas, so this
  example has no counterpart to it and says nothing about how atomvine compares with it.
- **Absolute scores are not comparable with the paper's Table 4**: different margins, and the
  paper's scale of net demand is not reproduced here (scores here are in GW).
- **ES, VS and DSS are estimated from 1,000 draws** (the same random numbers for every model at a
  step), so they carry a little Monte Carlo noise; the log score is exact.
- **CPU contention.** From about step 6,500 (late May) another job, a GPU benchmark, ran on the
  same machine. Median atomvine refit times were 0.082–0.086 s before it started and
  0.090–0.094 s after, while the data also grew from 70,000 to 80,000 observations. The band of
  slower refits (0.10–0.18 s) in August and September in the figure is most likely that job;
  the timings above include it, so the p95 is somewhat pessimistic.
- One run, one seed, one test year.

### Run

```bash
pip install atomvine pandas scipy matplotlib
# put GSPGroup_NetD_final.RData in examples/energy/data/, or pass --data PATH
python examples/energy/gb_net_demand.py --quick     # first three days of 2018, under a minute
python examples/energy/gb_net_demand.py             # all of 2018, about 35 minutes on 10 cores
python examples/energy/gb_net_demand.py --replot    # summarise and plot the saved per-step results
```

Per-step scores and timings are written to `examples/energy/data/gb_net_demand_steps.csv`.
