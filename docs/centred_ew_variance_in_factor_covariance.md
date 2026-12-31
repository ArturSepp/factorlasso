---
myst:
  html_meta:
    description: >-
      Which residual variance belongs in a factor covariance: the centred exponentially weighted
      convention, the split of a response variance into systematic and residual blocks, the four
      residual estimators of factorlasso and the measured size of the change.
---

# Centred EW variance in a factor covariance

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-12-31](https://github.com/ArturSepp/factorlasso/commit/ce4ce71538011798f96575d81882fc7413fdfe4d)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

A factor covariance $\Sigma_y = \beta \Sigma_x \beta^{\top} + D$ assembled from fitted loadings
should reproduce the variance of each response on its diagonal. The centred convention estimates
the factor covariance and the residual variances about weighted means at the estimation date,
with one divisor, and deducts nothing for the fitted loadings. This article gives the argument,
the residual estimators that `LassoModel` offers and the size of the change.

## Overview

The residual variance in $D$ can estimate the error variance $\sigma^2$ of the regression,
which standard errors need. The residual variance can instead estimate the part of the response
variance that the systematic block $\beta \Sigma_x \beta^{\top}$ leaves out. With fitted loadings the two targets
differ. The fitted loadings absorb part of the noise, and the systematic block already contains
that part.

For weighted least squares with an intercept, the centred systematic and residual blocks add up
to the centred variance of the response on every sample. An estimator that is unbiased for
$\sigma^2$ counts the absorbed noise a second time. In the worked example, with a span of 36 rows
and four factors, the hat-trace residual lifts the assembled variance 6.2% above the response
variance. With a span of 12 rows and eight factors the expected excess is 23% of the total
variance.

The convention entered the stack in four releases.

| Package | Release | Change |
|---|---|---|
| [qis](https://github.com/ArturSepp/QuantInvestStrats) | 6.6.0 | Demeaned EW variance and covariance use the weighted mean at the reporting date and the divisor $W - Q/W$. |
| factorlasso | 2.1.0 | `compute_ewm_covar(..., mean_adj_type="ewma")` returns the centred covariance. Fits report `residual_var` and `response_var`. |
| factorlasso | 2.2.0 | `residual_variance_estimator="centred"` supplies the residual block. The default stays `"weighted_hat_trace"`. |
| [FactorModels](https://github.com/ArturSepp/FactorModels) | 0.10.0 | Current and rolling fits use the centred factor covariance and `"centred"` residual variances by default. |

The centred residual is the estimate for covariance assembly. Standard errors, test statistics
and generalised least squares weights still need an estimate of $\sigma^2$, and the `LassoModel`
default keeps that target.

## Inputs, notation, and assumptions

| Symbol or input | Meaning | Convention |
|---|---|---|
| $x_t$, $y_t$ | Factor vector and one response on row $t$ | Per-period returns on the rows where the response and its factors are observed |
| $s$, $\lambda$ | EWMA span in rows and decay $\lambda = 1 - 2/(s+1)$ | `span` |
| $w_t$ | Weight $\lambda^{T-t}$ at the estimation date $T$ | Not normalised |
| $W$, $Q$ | Sums of $w_t$ and of $w_t^2$ | $W$ tends to $(s+1)/2$ on a long history |
| $c$ | Centred divisor $W - Q/W$ | Tends to $(s^2-1)/(2s)$ on a long history |
| $h$, $h_s$ | Weighted hat trace of the design with an intercept, and its slope part $h - Q/W$ | In the units of $W$ |
| $\hat\beta$, $e_t$ | Fitted loadings and fitted errors $y_t - \hat\beta^{\top} x_t$ | `coef_` |
| $\sigma^2$ | Error variance of the regression | Per period |
| $M$ | Number of factors | Columns of the factor panel |

We condition on the factor panel and on the observation calendar. The expectations in the
methodology assume errors with mean zero, no serial correlation and a common variance $\sigma^2$
on the weighted rows. The identity that splits the response variance needs no assumption on the
errors. All variances are per period, and assembly does not annualise. Gaps and late starters
follow the rules of [EWMA weighting and ragged histories](ewma_weighting_and_ragged_histories.md).

## Methodology

### Centred moments

The centred variance of a response and the centred covariance of the factors use weighted means
at the estimation date and the divisor $c$:

$$
V_y = \frac{1}{c} \sum_t w_t (y_t - \bar y)^2, \qquad
\hat\Sigma_x = \frac{1}{c} \sum_t w_t (x_t - \bar x)(x_t - \bar x)^{\top} .
$$

A bar denotes a weighted mean with weights $w_t/W$. On a complete history these estimates equal
the pandas results of `ewm(span=s).var()` and `ewm(span=s).cov()`. The
[qis article on the EW variance convention](https://github.com/ArturSepp/QuantInvestStrats/blob/main/docs/ewm_variance_convention.md)
proves that the divisor $c$ gives an unbiased variance and compares it with the earlier
conventions.

### The response variance splits into three terms

Take any loadings $\hat\beta$ with fitted errors $e_t$. Each centred response is the centred
systematic part plus the centred error, $y_t - \bar y = \hat\beta^{\top}(x_t - \bar x) + (e_t - \bar e)$.
Squaring and weighting gives

$$
V_y = \hat\beta^{\top} \hat\Sigma_x \hat\beta + D^{\mathrm{centred}} + 2 \hat\beta^{\top} \hat\gamma ,
$$

with the centred residual variance and the covariance of factors and fitted errors

$$
D^{\mathrm{centred}} = \frac{1}{c} \sum_t w_t (e_t - \bar e)^2, \qquad
\hat\gamma = \frac{1}{c} \sum_t w_t (x_t - \bar x)(e_t - \bar e) .
$$

Weighted least squares with an intercept sets $\hat\gamma$ to zero through its normal equations.
The systematic variance and the centred residual variance then add up to the response variance
on every sample, for any error distribution.

### Where the absorbed noise sits

A regression fits part of the noise in its sample. The fitted loadings move toward that noise,
so the systematic variance of the fitted loadings is larger on average than the systematic
variance of the true loadings. The weighted residual sum of squares is smaller on average by the
same amount. The transfer leaves the sum of the two blocks unchanged.

Let $X_c$ hold the centred factor rows, $\mathbf{W} = \operatorname{diag}(w)$ and
$G = X_c^{\top} \mathbf{W} X_c$. The weight that the fitted loadings consume is

$$
h_s = \operatorname{tr}\left[ G^{-1} X_c^{\top} \mathbf{W}^2 X_c \right] ,
$$

and the weighted hat trace of the design with an intercept is $h = Q/W + h_s$.

**Proposition.** Given the factor panel, weighted least squares with an intercept satisfies

$$
E\left[ \hat\beta^{\top} \hat\Sigma_x \hat\beta \right] = \beta^{\top} \hat\Sigma_x \beta + \sigma^2 \frac{h_s}{c}, \qquad
E\left[ D^{\mathrm{centred}} \right] = \sigma^2 \left( 1 - \frac{h_s}{c} \right) .
$$

**Proof.** The fitted loadings equal $\beta + G^{-1} X_c^{\top} \mathbf{W} \varepsilon$. The
quadratic form $\hat\beta^{\top} G \hat\beta$ then has mean $\beta^{\top} G \beta + \sigma^2 h_s$,
and division by $c$ gives the first result. The weighted residual sum of squares has mean
$\sigma^2 (W - h) = \sigma^2 (c - h_s)$, as the qis article shows for the weighted hat trace.
Division by $c$ gives the second result.

The two results sum to $\beta^{\top} \hat\Sigma_x \beta + \sigma^2$. The centred blocks are
therefore unbiased for the variance of the response given the factors. The centred residual
alone understates $\sigma^2$ by the absorbed share $h_s/c$, and the systematic block carries
that share.

The hat-trace estimator divides the same sum of squares by $W - h$ and is unbiased for
$\sigma^2$:

$$
D^{\mathrm{hat}} = D^{\mathrm{centred}} \frac{c}{c - h_s} .
$$

The assembled variance with $D^{\mathrm{hat}}$ exceeds the response variance by
$D^{\mathrm{centred}} h_s/(c - h_s)$ on every sample and by $\sigma^2 h_s/c$ in expectation.
Entries off the diagonal are the same under both estimators.

With equal weights the absorbed share is $M/(T-1)$. With EW weights the span takes the place of
the sample size, and the share is close to $M/(s-1)$ when $M$ is small against $s$.

### Four residual estimators and their targets

`LassoModel(residual_variance_estimator=...)` selects the divisor. The choice changes
`residual_var` and its floor count. Loadings, `response_var`, `ss_res` and the in-sample $R^2$
are the same under every value.

| Value | Residual variance | Target | Use |
|---|---|---|---|
| `"in_sample_mse"` | Mean square `ss_res` of the prepared regression | Residual level of the former running-mean convention | Reproducing earlier scales |
| `"weighted_hat_trace"` (default) | Centred sum of squares over $\max(W - h, W/n)$ on $n$ rows, with $h$ on the intercept and the nonzero loadings | $\sigma^2$ for the selected design | Standard errors, tests and GLS weights |
| `"effective_dof"` | Bootstrap divisor from `edf_draws` joint refits, seeded by `edf_seed` | $\sigma^2$ when penalties, signs and priors adapt the fit | The same uses for adaptive fits |
| `"centred"` | Centred sum of squares over $c$, or uncentred over $W$ for a fit without an intercept | Residual block of $\Sigma_y$ | Covariance assembly |

The count of nonzero loadings is an unbiased estimate of the degrees of freedom of a lasso fit
(Zou, Hastie and Tibshirani 2007). That result assumes Gaussian errors, a fixed design and
equal weights. The weighted hat trace on the selected design is its analogue under EW weights
and does not inherit the proof.

### Penalised fits leave a cross term

A penalty stops the fit before the normal equations hold, so $\hat\gamma$ differs from zero.
For the lasso, the first-order conditions make $\hat\beta^{\top} X_c^{\top} \mathbf{W} e$ equal
to a positive constant times `reg_lambda` times the L1 norm of the loadings. The loss
normalisation fixes the constant. The cross term $2 \hat\beta^{\top} \hat\gamma$ is then
positive, and the centred blocks add up to less than the response variance. We call the ratio
the closure of the assembled variance:

$$
\frac{\hat\beta^{\top} \hat\Sigma_x \hat\beta + D^{\mathrm{centred}}}{V_y} = 1 - \frac{2 \hat\beta^{\top} \hat\gamma}{V_y} .
$$

The same condition holds for any penalty that is a norm of the loadings, such as a group lasso.
Sign constraints and penalties centred on a prior target change the expression, and the closure
is then read from the fit. The cross term is systematic variance that the penalty removed from
the loadings. No residual divisor is built to return it.

### Size of the change against the former convention

Before these releases, the residual mean square and several EW estimates used deviations from a
running EW mean. On a complete history the running-mean variance has the long-run level
$(s-1)^2/[s(s+1)]$ of the centred variance. The centred convention multiplies such an estimate
by

$$
\frac{s(s+1)}{(s-1)^2} ,
$$

which is 1.060 at span 52, 1.087 at span 36 and 1.289 at span 12. Volatility rises by 2.9%,
4.3% and 13.5%.

One span scales the whole covariance by one number. Correlations, loadings and percentage risk
contributions keep their values, and volatility, tracking error and absolute risk contributions
scale by the square root. A model that mixes spans gives the short-span rows the larger
multiplier. With monthly rows at span 36 and quarterly rows at span 12, relative risk shifts
toward the quarterly responses. Risk budgets and limits calibrated on the former level bind
earlier under the centred level and need a new calibration.

Which estimates used the running-mean level depends on the package and the release. The qis
article lists the three conventions and the releases that used each.

## Worked example

The script
[examples/docs/centred_ew_variance_in_factor_covariance.py](../examples/docs/centred_ew_variance_in_factor_covariance.py)
runs the three parts below. Factors and errors are independent standard Gaussian draws, so every
variance is in units of the error variance. The intercept is 0.2 and the seed is fixed. The
solver is CVXPY with CLARABEL.

### One fit, three divisors

The first panel has 360 monthly rows, four factors with loadings of 0.4 and 200 responses that
share the factors. The fit uses span 36 and `reg_lambda=0`, which is weighted least squares with
an intercept.

```python
def fit_model(
    x: pd.DataFrame, y: pd.DataFrame, reg_lambda: float, estimator: str
) -> fl.LassoModel:
    """Fit the exponentially weighted lasso with the requested residual variance estimator."""
    model = fl.LassoModel(
        model_type=fl.LassoModelType.LASSO,
        reg_lambda=reg_lambda,
        span=SPAN,
        demean=True,
        warmup_period=None,
        residual_variance_estimator=estimator,
    )
    return model.fit(x=x, y=y)
```

The assembled variance is the diagonal of the matrix that `CurrentFactorCovarData` builds from
the fitted loadings, the centred factor covariance and the selected residual variances.

```python
def assembled_variances(model: fl.LassoModel, x: pd.DataFrame) -> np.ndarray:
    """Diagonal of ``beta Sigma_x beta' + D`` assembled from the fitted parts."""
    x_covar = fl.compute_ewm_covar(x.to_numpy(), span=SPAN, mean_adj_type="ewma")
    covar_data = fl.CurrentFactorCovarData(
        x_covar=pd.DataFrame(x_covar, index=x.columns, columns=x.columns),
        y_betas=model.coef_,
        y_variances=pd.DataFrame(
            {"residual_var": model.estimation_result_.residual_var}, index=model.coef_.index
        ),
    )
    return np.diag(covar_data.get_y_covar().to_numpy())
```

The long history gives $W = 18.5$ and $c = 18.0$. The realised design gives $h_s = 2.04$, an
absorbed share of 0.113.

| `residual_variance_estimator` | Mean residual variance | Mean closure |
|---|---|---|
| `"in_sample_mse"` | 0.801 | 0.961 |
| `"weighted_hat_trace"` | 0.983 | 1.06 |
| `"centred"` | 0.871 | 1.00 |

The true error variance is one. The hat-trace mean of 0.983 lies within sampling error of it.
The centred mean of 0.871 is close to the expected $1 - 0.113 = 0.887$. Only the centred
residual reproduces the response variance. The hat-trace closure equals one plus the residual
share times $h_s/(c - h_s) = 0.128$ for each response, which the script asserts response by
response. The centred residual is 1.087 times the `"in_sample_mse"` value at the median, the
multiplier of the former convention at span 36.

### Expected variances over four designs

The second part simulates 4,000 panels per design in NumPy. Each panel is a weighted least
squares fit with an intercept, loadings of 0.4 and unit factor and error variances. The history
is ten spans. For each batch of panels the script forms the weighted Gram matrices, the fitted
loadings, the residual sum of squares, the slope weight and the systematic variance.

```python
gram = np.einsum("ptm,t,ptk->pmk", xc, w, xc)
moment = np.einsum("ptm,t,pt->pm", xc, w, yc)
slopes = np.linalg.solve(gram, moment[:, :, None])[:, :, 0]
rss = np.square(yc - np.einsum("ptm,pm->pt", xc, slopes)) @ w
squared = np.einsum("ptm,t,ptk->pmk", xc, w * w, xc)
h_s = np.trace(np.linalg.solve(gram, squared), axis1=1, axis2=2)
systematic = np.einsum("pm,pmk,pk->p", slopes, gram, slopes) / divisor
```

The expected values are the conditional expectations of the proposition, averaged over the
simulated factor panels. Total bias is the mean assembled variance over the true variance, minus
one. Its standard error is 0.4% for both estimators at span 36. At span 12 it is 0.6% for the
centred estimator and 0.7% for the hat-trace estimator.

| Span | Factors | Absorbed share | Centred residual, expected and simulated | Hat-trace residual, simulated | Total bias with centred, simulated | Total bias with hat trace, expected and simulated |
|---|---|---|---|---|---|---|
| 36 | 4 | 0.107 | 0.893 and 0.894 | 1.00 | 0.3% | 6.5% and 6.8% |
| 36 | 8 | 0.206 | 0.794 and 0.794 | 1.00 | 0.3% | 9.0% and 9.3% |
| 12 | 4 | 0.298 | 0.702 and 0.697 | 0.993 | −0.6% | 18.1% and 17.4% |
| 12 | 8 | 0.523 | 0.477 and 0.478 | 1.00 | 0.2% | 23.0% and 23.2% |

The centred residual falls to 0.477 of the error variance at span 12 with eight factors, and
the assembled variance stays unbiased. The hat-trace residual is unbiased for the error variance
in every design and overstates the total variance by 6.5% to 23.0%. The absorbed share stays
below $M/(s-1)$, which is 0.114, 0.229, 0.364 and 0.727 for the four designs.

### A penalty leaves a cross term

The third panel has 36 responses and six factors over the same 360 rows. Each response loads
0.8 on one factor and 0.4 on the next, so 72 of 216 loadings differ from zero. We fit the lasso
at the package default `reg_lambda=1e-5` and at `reg_lambda=1e-2`, and measure the cross term and
the closure for each response.

```python
# twice the loadings times the centred covariance of factors and fitted errors
cross = 2.0 * np.sum(beta * centred_products(errors, x.to_numpy(), w), axis=1) / divisor
closure = assembled_variances(model, x) / response_var
```

| `reg_lambda` | Nonzero loadings | Cross term over response variance | Closure with `"centred"` | Closure with `"weighted_hat_trace"` | Closure with `"effective_dof"` |
|---|---|---|---|---|---|
| `1e-5` | 216 | 0.0002 | 1.00 | 1.10 | 1.10 |
| `1e-2` | 148 | 0.129 | 0.871 | 0.976 | 0.952 |

At the default penalty the cross term is 0.02% of the response variance and the centred blocks
close. Both estimators of $\sigma^2$ exceed the response variance by 10%. At the heavy penalty
the fit removes 12.9% of the response variance from the centred blocks. The script asserts that
the closure of the centred fit equals one minus the cross term. It also asserts that
$\hat\beta^{\top} X_c^{\top} \mathbf{W} e$ is the same multiple of the penalty for every response.

The hat-trace and effective-dof closures of 0.976 and 0.952 are nearer one at the heavy penalty.
Their excess over the centred residual and the cross term have separate causes. The excess
depends on the number of fitted loadings, and the cross term depends on the penalty.

```console
python examples/docs/centred_ew_variance_in_factor_covariance.py
```

The run takes about ten seconds and writes no files.

## Implementation in factorlasso

The article introduces no public name. It combines three entry points that other articles own.

| Step | Entry point | Owning article |
|---|---|---|
| Residual variances | `LassoModel(residual_variance_estimator="centred")`, read from `estimation_result_.residual_var` | [Sparse multi-output factor model](sparse_factor_model.md) |
| Factor covariance | `compute_ewm_covar(returns, span=span, mean_adj_type="ewma")` | [EWMA weighting, ragged histories and loss normalisation](ewma_weighting_and_ragged_histories.md) |
| Assembly | `CurrentFactorCovarData(x_covar=..., y_betas=..., y_variances=...)` | [Factor covariance assembly](factor_covariance_assembly.md) |

`residual_var` and `response_var` are NumPy arrays with one entry per response, in the order of
`coef_.index` and in per-period units. Multiply the factor covariance, the residual variances
and the response variances by the same periods per year to annualise. Under `"centred"`, a
demeaned fit with fewer than two usable rows reports NaN. Only the default estimator applies a
floor.

The `LassoModel` default stays `"weighted_hat_trace"`, so a covariance workflow selects
`"centred"` explicitly. [FactorModels](https://github.com/ArturSepp/FactorModels) sets
`"centred"` by default from release 0.10.0 and records the choice in the provenance of each fit.
Its article on the
[factor covariance with HCGL](https://github.com/ArturSepp/FactorModels/blob/main/docs/factor_covariance_hcgl.md)
covers mixed sampling frequencies and factor inception.

The closure of an assembled variance is a one-line check after any fit: divide the diagonal of
`get_y_covar()` by `response_var`.

## Interpretation and limitations

The expectations assume a common error variance on the weighted rows. EW weights are chosen
because variance moves, so the results hold to the extent that the variance is stable over about
one span. The three-term split of the response variance holds on every sample.

The centred residual is an input to a covariance. It understates the error variance by the
absorbed share, 52% at span 12 with eight factors, and standard errors computed from it would be
too small.

The estimator changes the diagonal of $\Sigma_y$ only. In the variance of a portfolio with
weights $a_i$ the two estimators differ by $\sum_i a_i^2 (D_i^{\mathrm{hat}} - D_i^{\mathrm{centred}})$.
The difference falls as the weights spread across responses. It matters most for concentrated
positions and for the tracking error of active weights in a few responses.

Under a penalty the centred blocks close below one. A closure well below one says that the
penalty removed systematic variance, and a lower penalty returns it. Replacing the residual with
the response variance minus the systematic variance restores the diagonal and leaves the shrunk
covariances between responses as they are.

The simulations use Gaussian draws, independent factors and loadings of 0.4. The proposition
does not need those choices. The quoted percentages depend on them through the share of residual
variance in the total.

A model that mixes spans changes relative risk between its blocks. Budgets and limits set on the
former level need a new calibration before the centred covariance enters production.

## See also

- [Sparse multi-output factor model](sparse_factor_model.md) for the estimator parameter and its
  divisors.
- [EWMA weighting, ragged histories and loss normalisation](ewma_weighting_and_ragged_histories.md)
  for the weights, gaps and `compute_ewm_covar`.
- [Factor covariance assembly](factor_covariance_assembly.md) for the containers and the unit
  contract.
- [Weighted regression and mean inference](weighted_inference.md) for standard errors of weighted
  regressions.
- [Exponentially weighted variance and the choice of mean](https://github.com/ArturSepp/QuantInvestStrats/blob/main/docs/ewm_variance_convention.md)
  in qis for the kernel, its proofs and the earlier conventions.
- [Factor covariance with HCGL](https://github.com/ArturSepp/FactorModels/blob/main/docs/factor_covariance_hcgl.md)
  in FactorModels for the default in a mixed-frequency pipeline.
- [API reference](api.rst) for signatures.

## References

- Zou, H., Hastie, T., and Tibshirani, R. (2007). On the "degrees of freedom" of the lasso.
  *The Annals of Statistics* 35(5), 2173-2192. DOI 10.1214/009053607000000127.
- The pandas development team. *Windowing operations*.
  [Exponentially weighted window](https://pandas.pydata.org/docs/user_guide/window.html#exponentially-weighted-window).
- Sepp, A. (2026). *Exponentially weighted variance and the choice of mean*. qis documentation.
  [Source](https://github.com/ArturSepp/QuantInvestStrats/blob/main/docs/ewm_variance_convention.md).
- [factorlasso software citation](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).
