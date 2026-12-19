---
myst:
  html_meta:
    description: >-
      Partial pooling of correlated mean estimates, with uncertain group centres
      and dispersions, explicit priors, joint posterior draws and numerical checks.
---

# Hierarchical pooling of correlated means

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-10-07](https://github.com/ArturSepp/factorlasso/commit/cd9b656254b215735eb2fcd2a2bf02704e252142)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

Partial pooling uses a shared distribution to stabilize related mean estimates while
retaining individual differences. This implementation accepts a full measurement-error
covariance and integrates uncertainty in both group centres and group dispersions.

## Overview

An observed cross-sectional spread combines latent heterogeneity and estimation noise.
A hierarchical model separates those components under explicit distributional assumptions.
The population dispersion parameter and the spread of posterior point estimates answer
different questions. Shrinkage compresses the latter. This distinction follows the
discussion of pooling in [Gelman and Pardoe (2006)](#references).

The likelihood may be supplied by [EWMA alpha uncertainty](alpha_uncertainty.md), or by
another estimator with a declared joint error covariance. The generic method does not
fit returns, alter EWMA spans, select factors or annualize its inputs.

## Inputs, notation, and assumptions

| Symbol or input | Meaning | Units and convention |
| --- | --- | --- |
| $y$ | Vector of estimated means | Caller-declared units, fixed ordered asset labels |
| $V$ | Full measurement-error covariance | Squared mean units, positive semidefinite, same ordered axes |
| $Z$ | Group-membership indicator matrix | One group per asset, ordered by first appearance |
| $\mu_g$ | Latent group centre | Mean units |
| $\tau_g$ | Latent between-asset standard deviation | Mean units, strictly positive continuous prior |
| $m_0,s_\mu,s_\tau$ | Prior locations and scales | Explicit caller choices, in mean units |

The Gaussian measurement-error model is conditional on the supplied covariance. A fitted
heteroskedasticity and autocorrelation consistent (HAC) covariance enters as a fixed
input. Its estimation uncertainty is outside the model. Measurement errors can be
correlated even though the latent random effects are conditionally independent.

## Methodology

Let $a$ collect the unobserved individual means. For asset $i$, $g(i)$ is its
group. Conditional on the centres and dispersions, the random effects have
diagonal covariance $D_\tau$. The model is

$$
y\mid a\sim N(a,V),\qquad
a\mid\mu,\tau\sim N(Z\mu,D_\tau),\qquad (D_\tau)_{ii}=\tau_{g(i)}^2.
$$

Independent group priors are $\mu_g\sim N(m_{0g},s_{\mu g}^2)$ and
$\tau_g\sim\operatorname{HalfNormal}(s_{\tau g})$. Let $P=\operatorname{diag}(s_\mu^2)$.
Integrating the group centres gives the marginal likelihood

$$
y\mid\tau\sim N(Zm_0,V+D_\tau+ZPZ^\top).
$$

With $K=D_\tau+ZPZ^\top$, the conditional mean of the latent vector is

$$
E[a\mid y,\tau]=Zm_0+K(K+V)^{-1}(y-Zm_0).
$$

At $V=0$ this equals $y$ for positive dispersions. For positive measurement
variance the gain depends on the full covariance, including shared errors.

Tensor Gauss-Legendre quadrature integrates group dispersions. By default a coarse
pilot concentrates the numerical nodes using a mixture with 20 percent half-normal prior
mass and 80 percent fitted lognormal mass. The prior/proposal density ratio is included
explicitly. The statistical prior is unchanged.
The proposal retains full positive support. The nonadaptive option uses the prior CDF.

Conditional simulation draws group centres, latent means and measurement noise from the
prior, then conditions those joint Gaussian draws on the observed vector. Sampling the
quadrature nodes with their posterior weights propagates dispersion uncertainty as well.
The returned covariance therefore includes uncertainty in both group-level parameters.

For a fixed quadratic functional $a^\top M a$, posterior mean $m$ and covariance $C$ obey

$$
E[a^\top M a\mid y]=m^\top M m+\operatorname{tr}(MC).
$$

Using only the functional at the posterior mean omits the uncertainty term. Nonlinear
functionals can instead be evaluated on the coupled posterior draws in their application.

## Worked example

Four synthetic annual mean returns share one group. The observation errors have
a common covariance of 0.0001 and an additional independent variance of 0.0002.
The inputs are decimal annual returns. The prior centre is zero.
Both prior scales are five percentage points.
There is no time-series warmup, decay or missing data in this cross-section.

```python
    ids = pd.Index(['A', 'B', 'C', 'D'])
    means = pd.Series([.02, -.01, .04, .00], index=ids)
    covariance = pd.DataFrame(.0002*np.eye(4)+.0001*np.ones((4, 4)),
                              index=ids, columns=ids)
    groups = pd.Series('group', index=ids)
    posterior = pool_gaussian_means(
        means, covariance, groups, mean_prior_scale=.05,
        dispersion_prior_scale=.05, quadrature_order=128, draws=4096, seed=37)
```

Here are the annual means in percent for the seeded run. The last column repeats
the calculation with the measurement covariance set to zero. The noisy case uses
128 quadrature nodes and 4,096 draws. The exact case needs only 24 nodes and
100 draws to illustrate that every conditional draw gives the observed means.

| Asset | Observed | Posterior mean | Posterior mean with zero error |
|---|---:|---:|---:|
| A | 2.00 | 1.62 | 2.00 |
| B | −1.00 | −0.18 | −1.00 |
| C | 4.00 | 2.87 | 4.00 |
| D | 0.00 | 0.41 | 0.00 |

B and C move inward because part of their observed separation may be noise. With
exact measurements the data fix both latent means. The posterior mean of the
group dispersion is 2.36 percentage points with the original errors. Computing
the spread of the four shrunken means would answer a different question.

The [offline example](../examples/docs/hierarchical_pooling.py) also integrates
the Gaussian update over the single dispersion with SciPy. It checks the
simulated means against that integral allowing for Monte Carlo error, checks
the evidence and dispersion mean independently, and verifies the exact-data limit.

## Implementation in factorlasso

`pool_gaussian_means` returns `HierarchicalMeanPosterior`. Both are exported from the
package root and `factorlasso.inference`. Required prior scales make modelling choices
explicit. Inputs with missing means, mismatched labels, invalid covariances or invalid
prior scales raise an error.

The result includes individual posterior summaries, the joint covariance, coupled latent
mean/group-centre/group-scale draws, group summaries, quadrature nodes and diagnostics.
Credible endpoints are equal-tail posterior quantiles. Group-dispersion endpoints interpolate
marginal quadrature CDF midpoints; other endpoints use conditional simulation. Repeat at
higher quadrature order and with independent draws to check integration and Monte Carlo precision separately.
The effective grid-node count measures weight concentration. It does not measure the number of independent posterior draws.

Run the script from the matching FactorLasso 1.4.0 checkout with its runtime dependencies.

```console
python examples/docs/hierarchical_pooling.py
```

The script prints percentages. In code, `posterior.estimates.posterior_mean`
keeps the original decimal units. Use `posterior.draws` for a weighted combination
so all assets in one calculation come from the same posterior draw.

## Interpretation and limitations

These intervals are posterior credible intervals under the stated hierarchy. They are
distinct from the [analytical confidence bounds](weighted_inference.md). Neither estimated
measurement covariance nor factor/model-selection uncertainty is automatically included.

Small groups may be prior-sensitive; compare plausible centre and dispersion scales.
The continuous half-normal prior has no atom at zero, so a positive lower dispersion
endpoint does not establish a test against identical latent means. A diffuse prior is
not assumption-free, and normal random effects may be unsuitable for multimodal groups.
Pooling categories should reflect meaningful similarity, not a desired numerical result.

Tensor cost grows exponentially with group count; `max_nodes` guards resources. The
method is intended for a small number of groups. Quadrature and finite draws are numerical
approximations, with no automatic convergence certificate. A coarse grid can severely
understate interval width; inspect refinement results before using the reported quantiles.
Near-singular plug-in covariance treats some contrasts as very precise and can strongly
affect inference. Correlated errors can move group centres away from raw class averages.

## See also

- [Residual alpha uncertainty](alpha_uncertainty.md)
- [Weighted regression and mean inference](weighted_inference.md)
- [Cluster stability and pooled scoring](cluster_stability_and_pooled_scoring.md)

## References

- Gelman, A. and Pardoe, I. (2006). Bayesian Measures of Explained Variance and Pooling
  in Multilevel (Hierarchical) Models. *Technometrics*, 48(2), 241–251.
  [DOI 10.1198/004017005000000517](https://doi.org/10.1198/004017005000000517).
  The correlated-input likelihood, half-normal prior and integration algorithm here are
  implementation choices. The paper supplies no coverage guarantee for this calculation.
- [factorlasso software citation](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).
