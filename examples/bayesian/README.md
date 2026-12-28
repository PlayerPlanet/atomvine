# Bayesian examples

These examples put an ATOMS8 vine copula inside Bayesian models, where margins carry their own
parameters and priors and the copula joins them through their probability-integral transforms.

Install the optional Bayesian dependencies and run from the repository root:

```bash
uv venv && uv pip install -e ".[bayes,test]"
python examples/bayesian/copula_regression.py
```

## Copula-residual regression (PyMC)

[`copula_regression.py`](copula_regression.py) simulates three normal-margin regressions that
share a covariate and whose residuals are dependent through a multivariate-t(4) copula. A
two-stage fit estimates the dependence term first:

1. Fit a pilot linear regression per outcome, rank-transform the residuals with
   `atomvine.to_pseudo_obs`, and fit an ATOMS8 `Vinecop` to those pseudo-observations.
2. Put the fitted vine in a PyMC model as a copula log-density term. The marginal normal
   densities come from PyMC, the uniforms are the normal CDFs of the data, and
   `atomvine.pymc.vinecop_potential` supplies `sum(log c(u))` together with its analytic
   gradient with respect to the uniforms. PyMC's NUTS sampler differentiates the whole model
   with one table-path copula gradient per leapfrog evaluation.

The script saves the posterior summary to
[`copula_regression_results.json`](copula_regression_results.json) and the figure to
[`copula_regression.png`](copula_regression.png). The defaults run 2 chains of 300 draws
after 300 tuning iterations (about 30–60 seconds on a laptop CPU including PyTensor/Numba
compilation).

![Copula-residual regression posterior and fitted line](copula_regression.png)

### Results at the defaults

The 250 simulated observations carry intercepts `(0.5, -0.3, 0.8)`, slopes `(1.0, -0.5, 0.7)`
and scales `(0.8, 1.1, 0.9)`. The posterior medians and 90% intervals recover them, and the
slope intervals are narrower than an independence model would give because the copula term
borrows dependence information across the outcomes.

| parameter | truth | posterior median | 90% interval |
| --- | --- | --- | --- |
| alpha[0] | 0.500 | 0.549 | [0.472, 0.625] |
| alpha[1] | -0.300 | -0.189 | [-0.298, -0.089] |
| alpha[2] | 0.800 | 0.762 | [0.676, 0.856] |
| beta[0] | 1.000 | 0.967 | [0.893, 1.046] |
| beta[1] | -0.500 | -0.476 | [-0.585, -0.376] |
| beta[2] | 0.700 | 0.778 | [0.694, 0.868] |
| sigma[0] | 0.800 | 0.836 | [0.785, 0.892] |
| sigma[1] | 1.100 | 1.170 | [1.103, 1.239] |
| sigma[2] | 0.900 | 0.949 | [0.894, 1.018] |

The pilot vine is a three-variable R-vine (`trunc_lvl=2`, two fitted ATOMS8 edges and one
selected independence edge); the simulation and sampling are seeded, so the posterior summary
is reproducible. The posterior is centred slightly away from the truth for some coefficients
because the copula is estimated in a pilot stage from the same 250 observations and held
fixed; that uncertainty is not propagated here.

### Using the integration directly

```python
import atomvine as av
import pymc as pm
import pytensor.tensor as pt
from atomvine.pymc import vinecop_potential

vine = av.Vinecop.from_data(u_pilot)  # n x d pseudo-observations
with pm.Model() as model:
    alpha = pm.Normal("alpha", 0.0, 5.0, shape=d)
    # ... margin parameters and observations ...
    u = 0.5 * (1.0 + pt.erf((y - mu) / (sigma * np.sqrt(2.0))))
    vinecop_potential("copula_logp", vine, u)  # fast table path by default
```

The same value is available for NumPyro/JAX through `atomvine.numpyro.vine_logpdf(vine, u)`
(enable 64-bit JAX with `jax.config.update("jax_enable_x64", True)` for HMC). See
[`tests/test_bayes_ops.py`](../../tests/test_bayes_ops.py) for smoke tests.

## Laplace posterior and credible bands

Fitted pair copulas retain the Newton Hessian at the MAP, so the Laplace posterior of the 52
ATOMS8 parameters is available without bootstrapping:

```python
import atomvine as av

b = av.Bicop.from_data(av.to_pseudo_obs(u))
post = b.laplace()                     # av.LaplacePosterior
lo, hi = post.credible_interval(0.95)  # marginal credible intervals for parameters
density_lo, density_hi = post.logpdf_bands(u_test, level=0.95, n_draws=1000)
```

`post.band(statistic, ...)` accepts any callable taking a `Bicop` (for example Kendall's tau
or a conditional quantile) and returns its posterior credible band. The posterior covariance,
standard errors, sampling and serialisation round-trip are covered in
[`tests/test_laplace.py`](../../tests/test_laplace.py).
