---
myst:
  html_meta:
    description: >-
      Joint dependent-wild bootstrap refits of production FCGL loadings, preserving
      ragged histories and testing the limits of nominal confidence coverage.
---

# Production factor-model bootstrap

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-10-22](https://github.com/ArturSepp/factorlasso/commit/8141e2e3577704ae539495d6a304aae0667d98be)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

A production-estimator bootstrap refits the same sparse estimator on perturbed
response histories. It measures sensitivity of the fitted loadings to sampling
noise while including data-dependent selection steps.

## Overview

The factor-cluster group LASSO (FCGL) estimator discovers response clusters, selects
automatic ordinary-least-squares prior centres, derives signs and penalty weights,
and solves a constrained, prior-centred convex problem. A confidence interval from
an independent weighted-least-squares fit describes a different estimator.
Full FCGL refits keep the production estimate as the reported point.

Full refitting captures selection instability. Confidence coverage needs a separate
audit. Shrinkage and thresholds can make ordinary bootstrap inference unreliable
near zero and prior centres [2, 3].

## Inputs, notation, and assumptions

| Input | Meaning | Convention |
|---|---|---|
| X | Observed factor panel | Fixed design in return or point-change units |
| Y | Asset responses | Original dates, frequency and missing mask retained |
| $\beta$ | Production coefficients | Assets by factors |
| w | Current asset exposures | Signed weights may sum above one |
| h | Bartlett bandwidth | Calendar distance at which multiplier correlation is zero |
| R | Bootstrap replications | 2,000 by default with a fixed seed |

Each call operates at one native cadence. Set the model's scalar `span`, penalty
and any cadence-specific clustering span or prior-HAC lag before calling. Missing
opening observations are retained. A factor row may be wholly missing only if all
responses are missing on that date. Partial factor rows, inadequate response
support and misaligned dates raise errors. The procedure holds factor values
and observation dates fixed.

## Methodology

For column vectors of returns, the fitted model gives the following residuals.

$$
\widehat Y_t = \widehat\alpha + \widehat\beta X_t,\qquad
e_{ti}=Y_{ti}-\widehat Y_{ti}.
$$

Centre residuals using the same squared EWMA observation weights as the production
quadratic loss. If $q_{ti}$ is the squared weight on an observed cell and zero
elsewhere, subtract $\sum_s q_{si} e_{si}/\sum_s q_{si}$ from each observed
residual of asset $i$. The sums use only observed cells. Keep the missing cells
empty. For calendar positions $c_t$ (row numbers by default), generate a Gaussian
multiplier vector $\xi$ with mean zero and covariance $K$ for each replication.

$$
K_{ts}=\max(0,1-\lvert c_t-c_s\rvert/h),\qquad
Y^*_{ti}=\widehat Y_{ti}+\widetilde e_{ti}\xi_t.
$$

Supply actual period numbers when entire dates are absent from the panel.
The same multiplier at a date applies to every asset. This retains observed
cross-asset residual dependence and permits time dependence through the Bartlett
kernel [1]. Residuals have no degrees-of-freedom rescaling; their finite-sample
shrinkage is one reason coverage must be checked.

Every draw starts from a deep copy of the original configuration. Clusters, automatic prior selection and centres,
automatic signs, adaptive weights and any data-dependent expert bounds are
recomputed. Explicit expert signs/targets, penalty settings and supplied external
group labels remain fixed. The current-fit bootstrap does not replay rolling
cluster smoothing, cross-validation or an upstream factor-selection procedure.

For each factor $f$, aggregate asset loadings within each draw before taking quantiles.

$$
b^*_f=\sum_i w_i \beta^*_{if}.
$$

At the default 95% level, `percentile` uses the 2.5th and 97.5th percentiles
of these draws. Let those endpoints be $L$ and $U$. For a fitted portfolio
loading $\widehat b_f$, `basic` returns $[2\widehat b_f-U,2\widehat b_f-L]$.
These endpoints can lie outside sign constraints. Report the original estimate
alongside either range. The midpoint can differ from the estimate.

## Worked example

Suppose a portfolio holds 80% of equity capital in Asset A and 40% in Asset B.
How far does its Equity loading move when we perturb the same dates for both assets?
The example generates 72 monthly decimal returns for Equity, Credit and the two
assets (seed 401). B starts 12 months late. The fit uses 72 and 60 observations,
an exponentially weighted span of 36, a 12-observation warm-up, weight-sum loss
normalisation, penalty $10^{-5}$ and CLARABEL. The prior uses ordinary least squares.
Single-factor signs drive both constraints and adaptive penalty weights.

Use the original weights in every joint draw. The calendar advances one month per
row. With bandwidth three, adjacent multipliers have correlation $2/3$ and those
three months apart have correlation zero. The two summaries reuse all 30 refits.

```python
bootstrap = bootstrap_factor_betas(model, x, y, draws=30, seed=92, bandwidth=3.)
weights = pd.Series({'Asset A': .8, 'Asset B': .4})
table = bootstrap.portfolio_intervals(weights, confidence=.95)
basic = bootstrap.portfolio_intervals(weights, confidence=.95, method='basic')
```

| Portfolio loading | Original fit | Percentile range | Basic range |
|---|---:|---:|---:|
| Equity | 0.854 | 0.744 to 0.932 | 0.775 to 0.963 |
| Credit | 0.236 | 0.195 to 0.268 | 0.205 to 0.278 |

Equity has the longer lower tail relative to its fitted loading. Reflecting each
endpoint around the fit moves that extra distance to the upper side. Both summaries
leave the exposure unchanged. The script multiplies the original weights by a
separate fit and reconstructs both ranges from the joint draws in pandas. Taking
weighted sums of individual asset quantiles would lose the pairing by draw.

These are pointwise stability ranges in loading units. There is no annualisation.
Thirty draws make the tail quantiles sensitive to individual draws. The table
shows one seeded run. Eigenvector signs can change across numerical libraries,
so a fixed seed need not give identical simulated paths on another machine.

## Implementation in factorlasso

`bootstrap_factor_betas` returns `FactorBootstrapResult`, which contains original
coefficients, joint draws, response support and per-draw diagnostics. Its
`intervals` and `portfolio_intervals` methods report estimates, endpoints,
bootstrap bias and near-zero frequency. Coverage status starts as
`coverage_not_validated` in the interval tables. The result metadata records
`coverage='not_validated'`. Increasing the draw count cannot validate coverage.

Run [the offline example](../examples/docs/production_bootstrap.py) from the
checkout that matches your installed FactorLasso version. The example requires CLARABEL.

```console
python examples/docs/production_bootstrap.py
```

The reproducible synthetic audit in
[benchmarks/bootstrap_coverage.py](../benchmarks/bootstrap_coverage.py) tests known
portfolio loadings under strong signals, weak/zero coefficients and a short,
ragged, correlated 13-factor design. It reports per-factor empirical coverage for
percentile and basic intervals, with binomial Wilson Monte Carlo bounds across
independent panels. It does not count correlated coefficients as independent
trials or change thresholds after seeing the results.

```console
python benchmarks/bootstrap_coverage.py --experiments 100 --draws 199 --workers 4 --output PATH
```

Choose a new output directory outside the checkout. More simulations improve the
precision of coverage measurement; they cannot establish universal validity.
Report both the simulation design and failed coverage cells. Report-range labels
must stay “stability” unless a defensible inference procedure is validated for the
intended target and setting.

## Interpretation and limitations

- Conditional inference excludes uncertainty in factor construction, synthetic
  product assumptions, chosen factor universe, current weights and future regimes.
- Full-model data-dependent steps are recomputed, but a fixed penalty does not
  include uncertainty from selecting that penalty elsewhere.
- Short and collinear histories can yield poor coverage or unstable decomposition.
  A coefficient constrained to zero by specification has no statistical interval;
  an automatically gated zero still has selection uncertainty.
- Percentile intervals can exclude the original estimate and need not be symmetric.
  Zero-width sampled intervals do not prove a population loading is known exactly.
- Bounds are pointwise, not simultaneous, posterior credible or future-P&L bands.
- For mixed cadences, do not independently bootstrap sleeves and then combine
  percentiles. A caller may supply coordinated date-labelled multipliers, but owns
  their cross-cadence construction and validation.
- Any solver failure aborts the run. Dropping difficult draws would distort the
  distribution. Inspect convergence across increasing draw counts and sensitivity
  to the dependence bandwidth before interpreting narrow endpoints.

## See also

- [Production factor-model test inversion](production_test_inversion.md)
- [Group penalties and FCGL](group_penalties_hcgl_fcgl.md)
- [Weighted regression inference](weighted_inference.md)
- [EWMA weighting and ragged histories](ewma_weighting_and_ragged_histories.md)

## References

1. Shao, X. (2010). The Dependent Wild Bootstrap. *Journal of the American Statistical
   Association*, 105(489), 218–235. [DOI](https://doi.org/10.1198/jasa.2009.tm08744).
   The smooth-statistic theory does not itself validate FCGL selection inference.
2. Chatterjee, A., and Lahiri, S. N. (2011). Bootstrapping Lasso Estimators.
   *Journal of the American Statistical Association*, 106(494), 608–625.
   [DOI](https://doi.org/10.1198/jasa.2011.tm10159).
3. Zhou, Q., and Min, S. (2017). Uncertainty Quantification Under Group Sparsity.
   *Biometrika*, 104(3), 613–632. [DOI](https://doi.org/10.1093/biomet/asx037).
   Its modified parametric bootstrap assumptions do not automatically extend to
   this data-clustered, constrained, prior-centred, dependent and ragged pipeline.
4. [factorlasso software citation](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).
