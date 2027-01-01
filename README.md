# factorlasso

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-03-22](https://github.com/ArturSepp/factorlasso/commit/3ea3c317f0c6bf663453c594ada381a96839f08a)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

[Publications and BibTeX](https://artursepp.github.io/ArturSepp/publications/?utm_source=github&utm_medium=readme&utm_campaign=factorlasso&utm_content=publications) · [Research, talks and slides](https://artursepp.com/research/?utm_source=github&utm_medium=readme&utm_campaign=factorlasso&utm_content=research)

**FactorLasso fits sparse multi-output regressions and factor models in Python.**
Use `LassoModel` to estimate how multiple responses depend on a common set of factors.
You can constrain individual loadings, shrink them towards prior values or select factors
jointly for groups of responses. Inspect the fitted loadings, intercepts and diagnostics,
then assemble a factor covariance matrix.

Install with `python -m pip install factorlasso` and try the [five-minute quickstart](#five-minute-quickstart).

[![PyPI](https://img.shields.io/pypi/v/factorlasso?style=flat-square)](https://pypi.org/project/factorlasso/)
[![Python](https://img.shields.io/pypi/pyversions/factorlasso?style=flat-square)](https://pypi.org/project/factorlasso/)
[![CI](https://github.com/ArturSepp/factorlasso/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ArturSepp/factorlasso/actions/workflows/ci.yml)
[![Stable documentation](https://readthedocs.org/projects/factorlasso/badge/?version=stable)](https://factorlasso.readthedocs.io/en/stable/)
[![License](https://img.shields.io/github/license/ArturSepp/factorlasso.svg?style=flat-square)](https://github.com/ArturSepp/factorlasso/blob/main/LICENSE)
[![Downloads](https://static.pepy.tech/badge/factorlasso)](https://pepy.tech/project/factorlasso)
[![Monthly](https://static.pepy.tech/badge/factorlasso/month)](https://pepy.tech/project/factorlasso)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArturSepp/factorlasso/blob/main/examples/readme_quickstart_colab.ipynb)

## Start here

[**Stable documentation on Read the Docs**](https://factorlasso.readthedocs.io/en/stable/) ·
[API reference](https://factorlasso.readthedocs.io/en/stable/api.html) ·
[Release history](https://github.com/ArturSepp/factorlasso/releases) ·
[Development docs (main)](https://factorlasso.readthedocs.io/en/latest/)

| Guide | What you can do |
|---|---|
| [Getting started](https://factorlasso.readthedocs.io/en/stable/getting-started.html) | Fit a model and [inspect the results](https://factorlasso.readthedocs.io/en/stable/completed_estimator.html). |
| [Choose a model](https://github.com/ArturSepp/factorlasso/blob/main/src/factorlasso/linear_model/README.md) | Compare all eight models by how they group responses and which constraints and priors they support. |
| [Choose a prior](https://github.com/ArturSepp/factorlasso/blob/main/src/factorlasso/priors/README.md) | Decide when to set a target, a bound or a penalty weight. [Trace one loading through four fits](https://github.com/ArturSepp/factorlasso/blob/main/examples/prior_decisions.py). |
| [Illustrative examples](https://factorlasso.readthedocs.io/en/stable/task-guides.html) | Browse 43 offline Python scripts by question, with suggestions for what to vary and inspect. |
| [Analytics gallery](https://factorlasso.readthedocs.io/en/stable/analytics_gallery.html) | Explore 22 figures with the synthetic data, assumptions and code behind each result. |
| [What's new](https://github.com/ArturSepp/factorlasso/releases/latest) | Read the latest release notes and see which guides, examples and package features changed. |

**Reading the code?** Open the [package map](https://github.com/ArturSepp/factorlasso/blob/main/src/factorlasso/README.md) or go directly to
[`LassoModel`](https://github.com/ArturSepp/factorlasso/blob/main/src/factorlasso/linear_model/_estimator.py).

**Sign-guided Lasso:** Sepp, A. (2026), [*A Sign-Guided Lasso for Multi-Response Regression with Correlated Predictors*](https://arxiv.org/abs/2612.42943).

**Methodology:** Sepp, A. and Kastenholz, M. A. (2026), *Gated Cluster-Pooled Sign Constraints for
Multi-Output Sparse Regression*, a revised working manuscript prepared for *Computational Statistics*. See
[Statement of need](#statement-of-need) for what each paper contributes, [Citation](#citation)
for the BibTeX entries and the [paper index](https://github.com/ArturSepp/factorlasso/blob/main/papers/README.md) for public availability.

---

## Why factorlasso

A fund may have a short return history and several highly correlated factors. In that setting,
a small change in the sample can move a loading from one factor to another. A mandate may
also rule out some exposures altogether.

With `factorlasso`, you can specify which exposures are possible, give individual loadings
a target and let related funds select factors together. The fitted matrix has one row per
response and one column per factor. Use the residuals to check what the factors missed
before using the loadings in a risk model.

### Key differentiators

**1. Per-element sign constraints.** Set a loading to zero, require either sign or leave it
free. One [sign matrix](https://factorlasso.readthedocs.io/en/stable/sign_constraints_and_priors.html)
can rule out an exposure for one fund while allowing it for another.

**2. Data-driven signs.** With `auto_sign_constraints=True`, the
[noise-floor gate](https://factorlasso.readthedocs.io/en/stable/gated_cluster_pooled_signs.html)
sets weak signals to zero. Explicit entries in your sign matrix take precedence.

**3. Prior-centred regularisation.** Give a loading a [target](https://factorlasso.readthedocs.io/en/stable/prior_targets.html)
in `factors_beta_prior`. The penalty shrinks that loading towards the target.
You can also estimate targets inside each training window with `apply_ols_prior=True`.

**4. Clustered group penalties.** [HCGL and FCGL](https://factorlasso.readthedocs.io/en/stable/group_penalties_hcgl_fcgl.html)
use clusters discovered from response correlations. HCGL groups loadings by asset.
FCGL groups assets in a cluster on each factor. Use `l1_weight` to add sparsity within groups.

**5. Residual validation.** [Check whether residual covariance is diagonal](https://factorlasso.readthedocs.io/en/stable/residual_diagnostics.html)
with `diagnose_residuals`. Use `LassoModelDiagonalityCV` to select the penalty on that criterion.

**6. Factor covariance with empirical residual correlation.** Set `residual_type="empirical"`
to include [correlation between residuals](https://factorlasso.readthedocs.io/en/stable/empirical_residual_correlation.html)
in the covariance estimate while preserving their individual variances.

### When to use it — and when not

Use FactorLasso for linear models with several responses when you need constraints on
individual loadings, prior targets or shared factor selection. For nonlinear models, random
effects or generalised linear models, choose a solver designed for that model family.
See the [workflow comparison](https://factorlasso.readthedocs.io/en/stable/comparison.html)
for alternatives. For factor histories use [FactorModels](https://github.com/ArturSepp/FactorModels).
For portfolio construction use [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios).

FactorLasso does not implement the Factor-Lasso of Hansen and Liao (2019), [“The Factor-Lasso and
K-Step Bootstrap Approach for Inference in High-Dimensional Economic Applications”](https://doi.org/10.1017/S0266466618000245),
*Econometric Theory* 35, 465–509.

## Installation

```bash
pip install factorlasso
```

Upgrade using

```bash
pip install --upgrade factorlasso
```

Requires Python ≥ 3.10, CVXPY ≥ 1.5.2, SciPy ≥ 1.15.0, and numpy / pandas / openpyxl. Matplotlib
is not a runtime dependency; `plot_signs()` and `RiskClusterReport.to_figures()` import it only
when called.

**Upgrading to 2.0** requires passing every `LassoModel` setting after `reg_lambda`
by keyword, for example `LassoModel(reg_lambda=0.01, span=36)`. The model and
both selectors reject fitted attributes such as `coef_` and `best_model_` at
construction. Call `fit` to populate them. See the
[2.0 migration guide](https://github.com/ArturSepp/factorlasso/blob/main/COMPATIBILITY.md#upgrading-to-20)
for details on copying and refitting.

For code predating 1.0, use the package root or capability subpackages in place
of the old flat modules. See the [compatibility policy](https://github.com/ArturSepp/factorlasso/blob/main/COMPATIBILITY.md)
for the import map and limits on loading pre-0.24 pickles.

## Table of contents

[Start here](#start-here) for the guides, examples and gallery.

1. [Why factorlasso](#why-factorlasso)
2. [Installation](#installation)
3. [Statement of need](#statement-of-need)
4. [Overview](#overview)
5. [Five-minute quickstart](#five-minute-quickstart)
6. [Examples](#examples)
7. [Testing](#testing)
8. [Changelog](#changelog)
9. [Feedback and contributing](#feedback-and-contributing)
10. [Citation](#citation)
11. [Ecosystem](#ecosystem)
12. [License](#license)
13. [Disclaimer](#disclaimer)

## Statement of need

Standard sparse-regression tools quietly misattribute risk in the regime financial factor models
live in: short samples, strongly correlated factors, and a group or cluster structure in the
loadings. `factorlasso` targets that regime. On a multi-asset benchmark it matches scikit-learn,
skglm, and asgl on generic accuracy while recovering a collinear credit factor that every one of
them shrinks to zero; the [credit-attribution case study](https://factorlasso.readthedocs.io/en/stable/app_multi_asset_credit_attribution.html)
and its [offline synthetic example](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/app_multi_asset_credit_attribution.py)
show how sign constraints, prior centres and grouped penalties affect factor attribution.
`factorlasso` is the estimation engine behind a multi-asset capital market assumptions and
allocation framework: the loadings it produces feed the ROSAA framework for robust strategic and
tactical asset allocation and the MATF-CMA framework for capital market assumptions.

| Software or paper | Implemented analytics | Where |
|---|---|---|
| [`factorlasso` software](#citation) | `LassoModel` supports sign constraints, priors, cross-validation, residual diagnostics, factor covariance assembly and scikit-learn integration. | [Sparse factor model](https://factorlasso.readthedocs.io/en/stable/sparse_factor_model.html), [software design](https://factorlasso.readthedocs.io/en/stable/software_design.html) |
| Sepp, A. (2026), [*A Sign-Guided Lasso for Multi-Response Regression with Correlated Predictors*](https://arxiv.org/abs/2612.42943), working paper | Multi-factor sign screening for correlated predictors | [Sign-guided Lasso](https://factorlasso.readthedocs.io/en/stable/gated_cluster_pooled_signs.html) |
| Sepp, A. and Kastenholz, M. A. (2026), *Gated Cluster-Pooled Sign Constraints for Multi-Output Sparse Regression*, revised working manuscript prepared for Computational Statistics | Cluster-pooled sign screening (`auto_sign_constraints`, `auto_sign_threshold_t`), matched fitted-estimator comparisons and limitations; the revised experiments do not validate adaptive weights or prior targets | [gated cluster-pooled signs](https://factorlasso.readthedocs.io/en/stable/gated_cluster_pooled_signs.html), [research availability](https://factorlasso.readthedocs.io/en/stable/scientific-replication.html) (current manuscript and replication maintained privately) |
| Sepp, A., Ossa, I. and Kastenholz, M. (2026), *Robust Optimization of Strategic and Tactical Asset Allocation for Multi-Asset Portfolios*, The Journal of Portfolio Management 52(4), 86–120 | The loadings that feed the ROSAA risk model, consumed through `factormodels` and `optimalportfolios` | [portfolio risk models](https://factorlasso.readthedocs.io/en/stable/app_portfolio_risk_models.html) |
| Sepp, A., Hansen, E. H. and Kastenholz, M. (2027), *Capital Market Assumptions and Strategic Asset Allocation Using Multi-Asset Tradable Factors*, [*The Journal of Portfolio Management*](https://doi.org/10.3905/jpm.2026.108), forthcoming. [SSRN supplement 6785958](https://ssrn.com/abstract=6785958) | The loadings and factor covariance behind the MATF capital market assumptions, consumed through `factormodels` | [factor covariance assembly](https://factorlasso.readthedocs.io/en/stable/factor_covariance_assembly.html) |

## Overview

The package root re-exports the public API; the capability subpackages are `linear_model`
(the `LassoModel` estimator, its dispatch over model types, nowcasting, the production
bootstrap and test inversion), `priors` (sign derivation, OLS priors, expert maps, bounds and
budget modes), `cluster` (dependence measures, hierarchical clustering, rolling smoothing and
stability statistics), `model_selection` (cross-validation and the diagonality selector),
`diagnostics` (residual diagnostics and cluster lineage), `covariance` (factor covariance
containers, residual correlation and alpha uncertainty), `inference` (weighted and HAC
inference, resampling and intervals) and `utils` (EWM, HAC and panel helpers).
The [software design guide](https://factorlasso.readthedocs.io/en/stable/software_design.html)
maps the package dependencies. The [API reference](https://factorlasso.readthedocs.io/en/stable/api.html)
groups public objects and estimator settings by topic.

### Methods

[Compare all eight modes](https://github.com/ArturSepp/factorlasso/blob/main/src/factorlasso/linear_model/README.md) and
[trace a prior into the fit](https://github.com/ArturSepp/factorlasso/blob/main/src/factorlasso/priors/README.md).

| `LassoModelType` | Penalty | Selected by | Article | Example |
|---|---|---|---|---|
| `LASSO` | `λ ‖β − β₀‖₁` with per-element sign constraints | default | [sign constraints and priors](https://factorlasso.readthedocs.io/en/stable/sign_constraints_and_priors.html) | [`sign_constraints_and_priors.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/sign_constraints_and_priors.py) |
| `RIDGE` | `λ ‖β‖²_F`, zero-centred and unconstrained | `model_type=RIDGE`; tune `reg_lambda` separately | [ridge baseline](https://factorlasso.readthedocs.io/en/stable/sparse_factor_model.html#ridge-baseline) | [`sparse_factor_model.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/sparse_factor_model.py) |
| `GROUP_LASSO` | group L2 over supplied `group_data` | `group_data` | [group penalties](https://factorlasso.readthedocs.io/en/stable/group_penalties_hcgl_fcgl.html) | [`group_penalties_hcgl_fcgl.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/group_penalties_hcgl_fcgl.py) |
| `HIERARCHICAL_CLUSTER_GROUP_LASSO` | `(1−α) λ Σ_g w_g ‖β_g − β₀‖_{2,1} + α λ ‖β − β₀‖₁` over each asset's loading row, clusters discovered from the response correlation | `cutoff_fraction` or `n_clusters`, `span`, `l1_weight` | [group penalties](https://factorlasso.readthedocs.io/en/stable/group_penalties_hcgl_fcgl.html), [cluster discovery](https://factorlasso.readthedocs.io/en/stable/cluster_discovery.html) | [`cluster_discovery.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/cluster_discovery.py) |
| `FACTOR_CLUSTER_GROUP_LASSO` | `(1−α) λ Σ_g w_g Σ_j ‖β_{g,j} − β⁰_{g,j}‖₂ + α λ ‖β − β⁰‖₁` over a cluster's assets on each factor | as HCGL | [group penalties](https://factorlasso.readthedocs.io/en/stable/group_penalties_hcgl_fcgl.html) | [`group_penalties_hcgl_fcgl.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/group_penalties_hcgl_fcgl.py) |
| `UNILASSO` | stage-1 univariate fits, stage-2 non-negative combination | `unilasso_loo`, `unilasso_non_negative` | [UniLasso](https://factorlasso.readthedocs.io/en/stable/unilasso.html) | [`unilasso.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/unilasso.py) |
| `COOPERATIVE_GROUP_LASSO`, `COOPERATIVE_CLUSTER_GROUP_LASSO` | positive and negative parts penalised as separate groups | `group_data` or `cutoff_fraction` | [cooperative LASSO](https://factorlasso.readthedocs.io/en/stable/cooperative_lasso.html) | [`cooperative_lasso.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/cooperative_lasso.py) |

Data-driven signs (`auto_sign_constraints`) and the empirical prior (`apply_ols_prior`) compose
with every prior-aware type; UniLasso rejects the prior flag and the cooperative types never
gate. Observation weighting is EWMA with the effective `span` (uniform when `None`); see
[EWMA weighting and ragged histories](https://factorlasso.readthedocs.io/en/stable/ewma_weighting_and_ragged_histories.html).

### Analytics at a glance

| Area | What the package computes |
|---|---|
| Estimation | `LassoModel.fit(x, y)` → `coef_` (N × M), `alpha_const_`, `intercept_`, `predict`, `score`, `summary()`, `plot_signs()`; NumPy or pandas inputs; `__sklearn_tags__` for `Pipeline`, `GridSearchCV` and `cross_val_score` |
| Sign derivation | `derived_signs_` from gated, cluster-pooled univariate slopes; explicit overrides per cell; adaptive L1 and adaptive group weights |
| Priors | Compare the final penalty target `penalty_centre_` with the fitted loadings `coef_`. Inspect supplied targets (`factors_beta_prior`), empirical OLS diagnostics (`ols_betas_`, `ols_r2_`, `ols_beta_prior_`, `effective_beta_prior_`) and [expert inputs](https://factorlasso.readthedocs.io/en/stable/expert_inputs.html). |
| Cluster discovery | `clusters_`, `linkage_`, `compute_clusters_from_corr_matrix`, `compute_rolling_smoothed_clusters` with an eligibility panel, `calibrate_partition_bonus` for the noise-floor partition bonus, `remove_first_principal_component` diagnostics |
| Cluster lineage and stability | `analyze_cluster_lineage` → persistent derived tracks and `RiskClusterReport` (offline diagnostic, not a signal); `compute_cluster_stability_statistics`, `score_with_stability_pooled_clusters`, `compute_co_association_panel` — point-in-time co-association weights; see [cluster lineage](https://factorlasso.readthedocs.io/en/stable/cluster_lineage.html) and [stability and pooled scoring](https://factorlasso.readthedocs.io/en/stable/cluster_stability_and_pooled_scoring.html) |
| Penalty selection | `LassoModelCV` (time-series expanding-window splits) and `LassoModelDiagonalityCV` (residual diagonality criterion) on shared splits and grid |
| Residual diagnostics | `diagnose_residuals`, `missing_factor_components`, `effective_sparsity`, `suggest_tolerance` |
| Factor covariance | `CurrentFactorCovarData`, `RollingFactorCovarData` → `B F B' + w D` with diagonal, empirical, shrinkage or clustered residuals. `estimate_residual_correlation` → `ResidualCorrelationData`; ticker filtering and Excel save/load |
| Nowcasting | `LassoModel.nowcast(target_factors, alpha_span)` → `LassoNowcastResult` with factor component, statistical alpha, residuals and diagnostics; fails closed on look-ahead; see [residual-alpha nowcasting](https://factorlasso.readthedocs.io/en/stable/residual_alpha_nowcasting.html) |
| Production inference | [production-estimator bootstrap](https://factorlasso.readthedocs.io/en/stable/production_bootstrap.html): full FCGL refits and joint coefficient draws with signed portfolio weights (95% percentile ranges labelled as stability ranges); [production test inversion](https://factorlasso.readthedocs.io/en/stable/production_test_inversion.html): candidate exposures tested through complete null refits |

## Five-minute quickstart

The Market and Style columns are orthogonal. With a penalty of 0.2, each plain loading
moves 0.1 towards zero, so you can check the fit by hand.

```python
import numpy as np
import pandas as pd
from factorlasso import LassoModel

REG_LAMBDA = 0.2
```

```python
x = pd.DataFrame({"Market": [-1.0, -1.0, 1.0, 1.0] * 8,
                  "Style": [-1.0, 1.0, -1.0, 1.0] * 8})
y = pd.DataFrame({"FundA": 0.8 * x.Market + 0.2 * x.Style,
                  "FundB": 0.3 * x.Market + 0.6 * x.Style})

# NaN leaves a sign free. Zero excludes a loading and 1 requires a non-negative loading.
signs = pd.DataFrame([[np.nan, 0.0], [1.0, np.nan]], index=y.columns, columns=x.columns)
prior = pd.DataFrame([[np.nan, np.nan], [np.nan, 0.6]], index=y.columns, columns=x.columns)

plain = LassoModel(reg_lambda=REG_LAMBDA).fit(x=x, y=y)
informed = LassoModel(reg_lambda=REG_LAMBDA,
                      factors_beta_loading_signs=signs,
                      factors_beta_prior=prior).fit(x=x, y=y)

table = pd.concat({"plain": plain.coef_, "signs and prior": informed.coef_}, axis=1)
print((table.round(2) + 0.0).to_string())
```

```text
       plain       signs and prior
      Market Style          Market Style
FundA    0.7   0.1             0.7   0.0
FundB    0.2   0.5             0.2   0.6
```

The hard zero removes FundA’s Style exposure, which the plain fit estimated at 0.1.
FundB’s Style loading stays at its prior target of 0.6 while the plain fit shrinks it to 0.5.

The API mirrors scikit-learn: `fit(x, y)`, `predict(x)`, `score(x, y)`, `get_params()`,
`set_params()`. Fitted attributes carry a trailing underscore. `fit`/`predict`/`score` accept
NumPy arrays as well as pandas objects, and the estimator declares `__sklearn_tags__`, so it
composes directly with `sklearn.pipeline.Pipeline`, `GridSearchCV`, and `cross_val_score`. The
[quickstart article](https://factorlasso.readthedocs.io/en/stable/quickstart.html) continues from return panels to a factor covariance
with [its script](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/quickstart.py).

## Examples

The [illustrative examples](https://factorlasso.readthedocs.io/en/stable/task-guides.html)
pair each question with an offline script. Select a filename to download it, or run the
script from a checkout that matches your installed version.

### Highlighted examples

**Why did a loading move?** In the [four-fit example](https://github.com/ArturSepp/factorlasso/blob/main/examples/prior_decisions.py),
the data stay fixed. The Style loading starts at 0.10, rises to 0.20 when the prior
targets its ordinary least squares estimate, and falls to zero under a hard constraint. Compare
`model.penalty_centre_` with `model.coef_` in each fit.

```bash
python examples/prior_decisions.py
```

**Prefer a visual comparison?** In the [analytics gallery](https://factorlasso.readthedocs.io/en/stable/analytics_gallery.html),
see [which loadings a group penalty selects](https://factorlasso.readthedocs.io/en/stable/analytics_gallery.html#what-a-group-penalty-selects)
or [how a prior changes the fitted loadings](https://factorlasso.readthedocs.io/en/stable/analytics_gallery.html#where-a-prior-centre-sends-the-loadings).

- [Completed estimator](https://factorlasso.readthedocs.io/en/stable/completed_estimator.html) — what a finished `LassoModel` carries, its
  units, dates, failure states and table export:
  [`examples/docs/completed_estimator.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/completed_estimator.py).
- [Credit-attribution case study](https://factorlasso.readthedocs.io/en/stable/app_multi_asset_credit_attribution.html) — sign constraints,
  prior centres and grouped penalties on a collinear credit factor:
  [`examples/docs/app_multi_asset_credit_attribution.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/app_multi_asset_credit_attribution.py).
- [Residual-alpha nowcasting](https://factorlasso.readthedocs.io/en/stable/residual_alpha_nowcasting.html) — a fitted, de-meaned model
  extrapolates a missing response return once the realised factor return is known:
  [`examples/docs/residual_alpha_nowcasting.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/residual_alpha_nowcasting.py).
- [Cluster lineage](https://factorlasso.readthedocs.io/en/stable/cluster_lineage.html) and
  [stability-pooled scoring](https://factorlasso.readthedocs.io/en/stable/cluster_stability_and_pooled_scoring.html) — persistent cluster
  tracks and point-in-time co-association weights from a rolling partition sequence:
  [`examples/docs/cluster_lineage.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/cluster_lineage.py),
  [`examples/docs/cluster_stability_and_pooled_scoring.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/cluster_stability_and_pooled_scoring.py).

### Runnable examples

Find more standalone scripts in [`examples/`](https://github.com/ArturSepp/factorlasso/tree/main/examples).

- [`readme_quickstart.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/readme_quickstart.py) — check a hard zero and a prior against the closed-form loadings.

- [`alpha_const_vs_intercept.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/alpha_const_vs_intercept.py) — the economic intercept
  and the CVXPY solver intercept conventions, explicitly.
- [`genomics_factor_model.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/genomics_factor_model.py) — QTL-style multi-response
  LASSO: genotype matrix → expression panel, with sign constraints derived from biological priors.
- [`finance_factor_model.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/finance_factor_model.py) — multi-asset factor decomposition
  with sign constraints and HCGL clustering.
- [`cv_lambda_selection.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/cv_lambda_selection.py) — time-series cross-validated
  `reg_lambda` selection via `LassoModelCV` with expanding-window splits.
- [`ols_prior.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/ols_prior.py) — weighted OLS prior checked against an independent
  least-squares calculation, with a prohibited-exposure (PE) exclusion.

The [article catalogue](https://factorlasso.readthedocs.io/en/stable/task-guides.html#scripts-by-article)
links each worked example to its script in [`examples/docs/`](https://github.com/ArturSepp/factorlasso/tree/main/examples/docs).

### From method to implementation

| Method | Implementation | Article · script |
|---|---|---|
| Gated cluster-pooled sign derivation and screening threshold (sign-guided and single-factor sign-guided Lasso) | `auto_sign_constraints`, `auto_sign_method`, `auto_sign_threshold_t`, `derived_signs_`, `compute_sign_guided_gate` | [article](https://factorlasso.readthedocs.io/en/stable/gated_cluster_pooled_signs.html) · [`gated_cluster_pooled_signs.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/gated_cluster_pooled_signs.py) |
| Adaptive L1 and adaptive group weights (Zou 2006; Wang and Leng 2008) | `auto_sign_adaptive_weights`, `auto_sign_adaptive_gamma`, `auto_sign_adaptive_floor` | [article](https://factorlasso.readthedocs.io/en/stable/adaptive_penalty_weights.html) · [`adaptive_penalty_weights.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/adaptive_penalty_weights.py) |
| HCGL and FCGL group penalties, sparse-group mixing | `HIERARCHICAL_CLUSTER_GROUP_LASSO`, `FACTOR_CLUSTER_GROUP_LASSO`, `l1_weight` | [article](https://factorlasso.readthedocs.io/en/stable/group_penalties_hcgl_fcgl.html) · [`group_penalties_hcgl_fcgl.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/group_penalties_hcgl_fcgl.py) |
| Distance transforms, dependence measures, dominant common-mode removal | `DistanceTransform`, `DependenceMeasure`, `ClusterCorrelationTransform` | [cluster discovery](https://factorlasso.readthedocs.io/en/stable/cluster_discovery.html), [common-mode removal](https://factorlasso.readthedocs.io/en/stable/common_mode_removal.html) · [`common_mode_removal.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/common_mode_removal.py) |
| Strict-factor-structure test and diagonality-based penalty selection | `diagnose_residuals`, `LassoModelDiagonalityCV`, `effective_sparsity` | [residual diagnostics](https://factorlasso.readthedocs.io/en/stable/residual_diagnostics.html), [penalty selection](https://factorlasso.readthedocs.io/en/stable/penalty_selection.html) · [`residual_diagnostics.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/residual_diagnostics.py) |
| Factor covariance with diagonal, empirical, shrinkage or clustered residuals | `CurrentFactorCovarData`, `RollingFactorCovarData`, `estimate_residual_correlation` | [factor covariance assembly](https://factorlasso.readthedocs.io/en/stable/factor_covariance_assembly.html), [empirical residual correlation](https://factorlasso.readthedocs.io/en/stable/empirical_residual_correlation.html) · [`factor_covariance_assembly.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/factor_covariance_assembly.py) |
| Production bootstrap and test inversion | FCGL refits with joint coefficient draws; null refits of candidate exposures | [production bootstrap](https://factorlasso.readthedocs.io/en/stable/production_bootstrap.html), [production test inversion](https://factorlasso.readthedocs.io/en/stable/production_test_inversion.html) · [`production_bootstrap.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/production_bootstrap.py), [`production_test_inversion.py`](https://github.com/ArturSepp/factorlasso/blob/main/examples/docs/production_test_inversion.py) |

## Testing

```bash
uv sync --locked --group test
uv run --no-sync pytest
uv run --locked --only-group lint ruff check src/factorlasso tests
```

The suite covers estimator contracts, independent EWMA references, covariance assembly, cluster
diagnostics, and numerical parity with scikit-learn and skglm on their shared LASSO surface.
Matplotlib-dependent tests skip when it is not installed, so a core install stays green.

## Changelog

Release history is maintained in [CHANGELOG.md](https://github.com/ArturSepp/factorlasso/blob/main/CHANGELOG.md).

## Feedback and contributing

<a name="feedback-contributing"></a>

- **Bug:** use the [bug-report form](https://github.com/ArturSepp/factorlasso/issues/new?template=bug_report.yml) with the version, Python/platform, a minimal reproducer, and expected versus actual output.
- **Feature:** use the [feature-request form](https://github.com/ArturSepp/factorlasso/issues/new?template=feature_request.yml) and describe the estimation goal, current workaround, and smallest useful API. In particular: which grouping, constraint, or covariance diagnostic is missing?
- **Question or methodology:** search or open an [issue](https://github.com/ArturSepp/factorlasso/issues) and identify the estimator, paper section, or convention involved.
- **Contribution:** follow [CONTRIBUTING.md](https://github.com/ArturSepp/factorlasso/blob/main/CONTRIBUTING.md) and look for [`good first issue`](https://github.com/ArturSepp/factorlasso/labels/good%20first%20issue) or [`help wanted`](https://github.com/ArturSepp/factorlasso/labels/help%20wanted) work.

## Citation

A machine-readable citation is available in [`CITATION.cff`](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

Please cite the version of `factorlasso` you used. For sign-guided Lasso or cluster-pooled
screening, also cite the relevant methodology paper below. Cite the relevant framework papers for applications
to portfolio allocation or capital market assumptions.

```bibtex
@software{factorlasso,
  author  = {Sepp, Artur and Kastenholz, Mika},
  title   = {factorlasso: Sparse Multi-Output Factor-Model Estimation in
             {Python}},
  year    = {2026},
  version = {2.2.1},
  url     = {https://github.com/ArturSepp/factorlasso},
}

@unpublished{sepp2026signguided,
  author  = {Sepp, Artur},
  title   = {A Sign-Guided Lasso for Multi-Response Regression with Correlated Predictors},
  year    = {2026},
  note    = {Working paper},
  doi     = {10.48550/arXiv.2612.42943},
  url     = {https://arxiv.org/abs/2612.42943}
}

@misc{SeppKastenholz2026sign,
  author  = {Sepp, Artur and Kastenholz, Mika A.},
  title   = {Gated Cluster-Pooled Sign Constraints for Multi-Output
             Sparse Regression},
  year    = {2026},
  note    = {Revised working manuscript; prepared for Computational Statistics.}
}

@article{SeppOssaKastenholz2026,
  author  = {Sepp, Artur and Ossa, Ivan and Kastenholz, Mika},
  title   = {Robust Optimization of Strategic and Tactical Asset Allocation
             for Multi-Asset Portfolios},
  journal = {The Journal of Portfolio Management},
  year    = {2026},
  volume  = {52},
  number  = {4},
  pages   = {86--120},
  doi     = {10.3905/jpm.2025.1.806},
  url     = {https://eprints.pm-research.com/17511/143431/index.html}
}

@article{SeppHansenKastenholz2026MATF,
  author  = {Sepp, Artur and Hansen, Emilie H. and Kastenholz, Mika},
  title   = {Capital Market Assumptions and Strategic Asset Allocation Using Multi-Asset Tradable Factors},
  journal = {The Journal of Portfolio Management},
  year    = {2027},
  doi     = {10.3905/jpm.2026.108},
  note    = {Forthcoming. Supplement DOI 10.2139/ssrn.6785958},
  url     = {https://doi.org/10.3905/jpm.2026.108}
}
```

## Ecosystem

This package is part of an open-source Python stack for quantitative finance. The
[ArturSepp profile](https://github.com/ArturSepp) is the canonical catalogue:

| Package | Purpose |
|---|---|
| [`qis`](https://github.com/ArturSepp/QuantInvestStrats) | Performance analytics, backtesting, and factsheet reporting |
| [`optimalportfolios`](https://github.com/ArturSepp/OptimalPortfolios) | Portfolio construction and rolling backtesting |
| [`factorlasso`](https://github.com/ArturSepp/factorlasso) *(this package)* | Sparse factor-model estimation |
| [`factormodels`](https://github.com/ArturSepp/FactorModels) | Factor definitions, histories, fitted loadings and covariance |
| [`bbg-fetch`](https://github.com/ArturSepp/BloombergFetch) | Bloomberg data in pandas DataFrames |
| [`option-chain-analytics`](https://github.com/ArturSepp/OptionChainAnalytics) | Point-in-time option-chain data and queries |
| [`vanilla-option-pricers`](https://github.com/ArturSepp/VanillaOptionPricers) | Numba-vectorised BSM and Bachelier pricing |
| [`stochvolmodels`](https://github.com/ArturSepp/StochVolModels) | Stochastic-volatility pricing and calibration |
| [`vol-trading-strats`](https://github.com/ArturSepp/VolTradingStrats) | Option strategy backtests with delta hedging and P&L attribution |
| [`trendfollowing`](https://github.com/ArturSepp/TrendFollowingSystems) | Closed-form trend-following analytics |
| [`privateassets`](https://github.com/ArturSepp/privateassets) | Multi-factor PME for private assets |
| [`goal-based-allocation`](https://github.com/ArturSepp/GoalBasedAllocation) | Goal-based allocation under regime-switching jump-diffusions |

`factorlasso` has no runtime dependency on another package in the stack.
The public [FactorModels](https://github.com/ArturSepp/FactorModels) package requires it.
[`privateassets`](https://github.com/ArturSepp/privateassets) uses it through its optional `factors` extra.

## License

MIT — see [`LICENSE`](https://github.com/ArturSepp/factorlasso/blob/main/LICENSE) and the retained attributions in [`NOTICE`](https://github.com/ArturSepp/factorlasso/blob/main/NOTICE).

`1.0.4.post1` is the first verified MIT release after the GPL release series. It changes
licensing and release documentation; the 1.0.4 estimator API, numerical implementation and
defaults are unchanged. Earlier GPL releases and their grants remain available under their
original terms. This licence covers the package source and applicable documentation, examples
and synthetic fixtures. Dependencies, vendor data and SDKs, and manuscripts retain their own
terms; the package licence does not relicense them.

## Disclaimer

`factorlasso` is distributed FREE & WITHOUT ANY WARRANTY under the MIT License. See
[LICENSE](https://github.com/ArturSepp/factorlasso/blob/main/LICENSE) in the release for details. Use the routes in
[Feedback and contributing](#feedback-and-contributing) for bugs, feature requests and
methodology questions.
