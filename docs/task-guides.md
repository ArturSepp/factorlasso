---
myst:
  html_meta:
    description: >-
      Run a sign-constrained LASSO fit in Python on synthetic data. Find working examples for
      prior loadings, cluster-based penalties and factor covariance estimation.
---

<a id="examples-and-recipes"></a>

# Python examples for constrained LASSO and factor models

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/factorlasso/commit/c89cf6d380358d4744592feeccb6073d989bc004)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

Choose from **43 offline examples**. Jump to [scripts by article](#scripts-by-article)
or [standalone examples](#standalone-examples). Download a script by selecting its
filename, or run it from a checkout that matches your installed version.
See [versions and compatibility](index.md#versions-and-compatibility).

Start with [a completed fit](../examples/docs/completed_estimator.py),
[compare group penalties](../examples/docs/group_penalties_hcgl_fcgl.py) or
[trace one loading through four fits](../examples/prior_decisions.py).
For the last comparison run `python examples/prior_decisions.py` from the repository
root and vary `REG_LAMBDA`. Watch how the Style loading responds to a target and
then to a hard zero.

For inference and uncertainty, try [conditional signs](../examples/docs/conditional_pooled_signs_theory.py),
[hierarchical pooling](../examples/docs/hierarchical_pooling.py),
[bootstrap ranges](../examples/docs/production_bootstrap.py) or
[test inversion](../examples/docs/production_test_inversion.py).

## Hard signs and a prior centre

From a source checkout, run this fit and print the three responses' factor loadings:

```console
python -c "from examples.docs.task_guides import constrained_fit; print(constrained_fit()[0].coef_)"
```

In `factors_beta_loading_signs`, 1 constrains a loading to be non-negative, $-1$ non-positive, 0
fixes it at zero and `NaN` leaves it free; `factors_beta_prior` centres the penalty on a supplied
loading. Rows are responses and columns factors in both.

```python
def constrained_fit() -> tuple[fl.LassoModel, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hard signs and a prior centre on three responses, one with a late start."""
    rng = np.random.default_rng(12)
    index = pd.date_range("2020-01-31", periods=80, freq="ME")
    x = pd.DataFrame(rng.normal(size=(80, 2)), index=index, columns=["growth", "rates"])
    beta = np.array([[0.7, -0.2], [-0.4, 0.0], [0.1, 0.6]])
    y = pd.DataFrame(x.to_numpy() @ beta.T + 0.04 * rng.normal(size=(80, 3)),
                     index=index, columns=["asset_a", "asset_b", "asset_c"])
    y.loc[index[:8], "asset_c"] = np.nan
    signs = pd.DataFrame([[1.0, np.nan], [-1.0, 0.0], [np.nan, 1.0]],
                         index=y.columns, columns=x.columns)
    prior = pd.DataFrame(0.0, index=y.columns, columns=x.columns)
    prior.loc["asset_a", "growth"] = 0.5
    model = fl.LassoModel(
        reg_lambda=1e-3,
        span=20,
        warmup_period=12,
        factors_beta_loading_signs=signs,
        factors_beta_prior=prior,
    ).fit(x=x, y=y)
    return model, x, y, signs
```

The fitted loadings respect every constraint, the late-starting response is masked rather than
imputed (`valid_mask_`), and `derived_signs_` holds the sign matrix the solver received. See
[sign constraints and priors](sign_constraints_and_priors.md) and
[EWMA weighting and ragged histories](ewma_weighting_and_ragged_histories.md).

## Scripts by article

Use the question to open the article and the filename to read its runnable source.
Run the supplied script first. Some scripts check their results silently. For a new
comparison call the example function again or vary a copy of the fit, keeping the
original checks as a reference. The articles explain how to read the output.
Run a script with its relative path, for example `python examples/docs/quickstart.py`.

| Question and article | Script in `examples/docs/` | What to inspect |
|---|---|---|
| [Which loadings did the first fit select?](getting-started.md) | [`getting_started.py`](../examples/docs/getting_started.py) | Change the penalty and compare coefficients. |
| [What makes a fit usable?](completed_estimator.md) | [`completed_estimator.py`](../examples/docs/completed_estimator.py) | Change the response noise and check `ss_res` against the direct residual variance. |
| [How do returns become a risk model?](quickstart.md) | [`quickstart.py`](../examples/docs/quickstart.py) | Vary `N_SPLITS` and follow the selected penalty into the covariance error. |
| [How does shrinkage change loadings?](sparse_factor_model.md) | [`sparse_factor_model.py`](../examples/docs/sparse_factor_model.py) | Compare sparse, ridge and pooled fits as the penalty grows. |
| [Does a late start matter?](ewma_weighting_and_ragged_histories.md) | [`ewma_weighting_and_ragged_histories.py`](../examples/docs/ewma_weighting_and_ragged_histories.py) | Switch `loss_normalization` and compare loadings for late starts. |
| [How does a sign differ from a target?](sign_constraints_and_priors.md) | [`sign_constraints_and_priors.py`](../examples/docs/sign_constraints_and_priors.py) | Follow a constrained cell along the penalty path. |
| [Which sign survives the gate?](gated_cluster_pooled_signs.md) | [`gated_cluster_pooled_signs.py`](../examples/docs/gated_cluster_pooled_signs.py) | Vary the threshold and compare single-factor and joint evidence. |
| [What can a sign error cost?](conditional_pooled_signs_theory.md) | [`conditional_pooled_signs_theory.py`](../examples/docs/conditional_pooled_signs_theory.py) | Compare mean squared error for `exclude` and `release` at one threshold. |
| [Which factor should receive a target?](prior_targets.md) | [`prior_targets.py`](../examples/docs/prior_targets.py) | Compare automatic and named targets as `reg_lambda` increases. |
| [How much room does a peer budget allow?](expert_inputs.md) | [`expert_inputs.py`](../examples/docs/expert_inputs.py) | Compare `FLOOR` and `PRIOR` for fund0 at zero penalty. |
| [How uncertain is a prior?](prior_inference.md) | [`prior_inference.py`](../examples/docs/prior_inference.py) | Compare interval widths with and without adaptive calibration. |
| [Which coefficients shrink more?](adaptive_penalty_weights.md) | [`adaptive_penalty_weights.py`](../examples/docs/adaptive_penalty_weights.py) | Toggle `adaptive` and compare errors for small and large loadings. |
| [Which cells are selected together?](group_penalties_hcgl_fcgl.md) | [`group_penalties_hcgl_fcgl.py`](../examples/docs/group_penalties_hcgl_fcgl.py) | Switch from HCGL to FCGL and compare selected rows and blocks. |
| [Do groups favour a common sign?](cooperative_lasso.md) | [`cooperative_lasso.py`](../examples/docs/cooperative_lasso.py) | Follow a conflicting sign as `reg_lambda` increases. |
| [Does univariate screening help?](unilasso.md) | [`unilasso.py`](../examples/docs/unilasso.py) | Toggle leave-one-out screening and count retained noise cells. |
| [Which penalty should I use?](penalty_selection.md) | [`penalty_selection.py`](../examples/docs/penalty_selection.py) | Omit a driver and compare the selected penalties and `passed_`. |
| [Did I miss a factor?](residual_diagnostics.md) | [`residual_diagnostics.py`](../examples/docs/residual_diagnostics.py) | Compare the residual spectrum with and without it. |
| [Which responses belong together?](cluster_discovery.md) | [`cluster_discovery.py`](../examples/docs/cluster_discovery.py) | Change the dependence measure and compare partitions. |
| [Is a common shock hiding groups?](common_mode_removal.md) | [`common_mode_removal.py`](../examples/docs/common_mode_removal.py) | Compare partitions before and after component removal. |
| [How often do groups change?](rolling_cluster_smoothing.md) | [`rolling_cluster_smoothing.py`](../examples/docs/rolling_cluster_smoothing.py) | Compare rolling memberships under different smoothers. |
| [Which memberships are reliable?](cluster_stability_and_pooled_scoring.md) | [`cluster_stability_and_pooled_scoring.py`](../examples/docs/cluster_stability_and_pooled_scoring.py) | Vary `STABILITY_SPAN` and compare stable and reassigned members. |
| [Did a group change or just its ID?](cluster_lineage.md) | [`cluster_lineage.py`](../examples/docs/cluster_lineage.py) | Compare `mcf` and `hungarian` matches across dates. |
| [How much risk is systematic?](factor_covariance_assembly.md) | [`factor_covariance_assembly.py`](../examples/docs/factor_covariance_assembly.py) | Compare March and June releases, then check monthly sample and annual scenario units. |
| [Which residual variance belongs in a factor covariance?](centred_ew_variance_in_factor_covariance.md) | [`centred_ew_variance_in_factor_covariance.py`](../examples/docs/centred_ew_variance_in_factor_covariance.py) | Vary the span and factor count, then compare the assembled variance with the response variance. |
| [Do residuals move together?](empirical_residual_correlation.md) | [`empirical_residual_correlation.py`](../examples/docs/empirical_residual_correlation.py) | Move shrinkage from zero to one and compare portfolio and individual risk. |
| [How precise is a residual mean?](alpha_uncertainty.md) | [`alpha_uncertainty.py`](../examples/docs/alpha_uncertainty.py) | Lengthen the initial gap in series b and inspect its weight mass. |
| [What does a nowcast add?](residual_alpha_nowcasting.md) | [`residual_alpha_nowcasting.py`](../examples/docs/residual_alpha_nowcasting.py) | Vary `ALPHA_SPAN` and compare errors by group. |
| [How do dependence assumptions affect intervals?](weighted_inference.md) | [`weighted_inference.py`](../examples/docs/weighted_inference.py) | Compare monthly and issuer-clustered standard errors on the same scores. |
| [What changes under pooling?](hierarchical_pooling.md) | [`hierarchical_pooling.py`](../examples/docs/hierarchical_pooling.py) | Set the measurement covariance to zero and compare pooled means. |
| [How stable are fitted exposures?](production_bootstrap.md) | [`production_bootstrap.py`](../examples/docs/production_bootstrap.py) | Compare percentile and basic ranges from the same joint portfolio draws. |
| [Which exposure values are plausible?](production_test_inversion.md) | [`production_test_inversion.py`](../examples/docs/production_test_inversion.py) | Test the fitted Equity loading and zero, then inspect the refit count and probability. |
| [Where did the credit loading go?](app_multi_asset_credit_attribution.md) | [`app_multi_asset_credit_attribution.py`](../examples/docs/app_multi_asset_credit_attribution.py) | Compare credit attribution with and without a prior as the penalty grows. |
| [Can gene responses share signs?](app_sign_pooling_genomics.md) | [`app_sign_pooling_genomics.py`](../examples/docs/app_sign_pooling_genomics.py) | Vary the sign threshold and count retained signs by gene group. |
| [Can one fit support risk and return estimates?](app_portfolio_risk_models.md) | [`app_portfolio_risk_models.py`](../examples/docs/app_portfolio_risk_models.py) | Vary `REG_LAMBDA` and follow loadings into risk and expected returns. |
| [How do I combine these choices?](#recipes) | [`task_guides.py`](../examples/docs/task_guides.py) | Compare the constrained fit with the automatic prior enabled. |

## Standalone examples

| Question | Script in `examples/` | What to inspect |
|---|---|---|
| How do I check a fit by hand? | [`readme_quickstart.py`](../examples/readme_quickstart.py) | Compare the plain fit with a hard zero for FundA and a Style target for FundB. |
| Why did a single loading move? | [`prior_decisions.py`](../examples/prior_decisions.py) | Vary `REG_LAMBDA` and compare each target with its fitted loading. |
| How do I fit a multi-asset model? | [`finance_factor_model.py`](../examples/finance_factor_model.py) | Vary `reg_lambda` and follow constrained loadings into covariance. |
| How do I supply loadings to skfolio? | [`skfolio_loading_matrix.py`](../examples/skfolio_loading_matrix.py) | Install skfolio separately and compare the adapter’s loadings and intercepts with a direct fit. |
| Can I constrain gene responses? | [`genomics_factor_model.py`](../examples/genomics_factor_model.py) | Change `reg_lambda` and inspect signs and pathway loading errors. |
| Which penalty predicts well? | [`cv_lambda_selection.py`](../examples/cv_lambda_selection.py) | Change `n_splits` and compare expanding-window scores. |
| Which OLS targets remain admissible? | [`ols_prior.py`](../examples/ols_prior.py) | Compare selected and effective targets when a hard zero blocks a factor. |
| Which intercept enters prediction? | [`alpha_const_vs_intercept.py`](../examples/alpha_const_vs_intercept.py) | Compare `alpha_const_` and `intercept_` across spans. |

## Recipes

The recipes are excerpts of
[`examples/docs/task_guides.py`](../examples/docs/task_guides.py), which checks structural
contracts rather than solver-sensitive decimals.

### Automatic prior centres

```python
def automatic_prior_fit(x: pd.DataFrame, y: pd.DataFrame, signs: pd.DataFrame) -> fl.LassoModel:
    """OLS prior centres from the highest-R-squared factor, at the loss span of the fit."""
    return fl.LassoModel(
        span=20, apply_ols_prior=True, prior_selection_type="highest_r2",
        factors_beta_loading_signs=signs,
    ).fit(x=x, y=y, span=16)
```

The centres use the span of the fit, 16 here because `fit(span=...)` overrides the model's span;
`ols_betas_` and `ols_r2_` keep the univariate regressions, and a centre that conflicts with a
hard zero is set to zero in `effective_beta_prior_`. See [prior targets](prior_targets.md).

### A discovered partition

```python
def two_cluster_fit() -> fl.LassoModel:
    """HCGL asked to discover at most two groups of four responses."""
    rng = np.random.default_rng(23)
    x = pd.DataFrame(rng.normal(size=(90, 2)), columns=["market", "style"])
    common_1, common_2 = rng.normal(size=90), rng.normal(size=90)
    y = pd.DataFrame({"a": common_1 + 0.15 * rng.normal(size=90),
                      "b": common_1 + 0.15 * rng.normal(size=90),
                      "c": common_2 + 0.15 * rng.normal(size=90),
                      "d": common_2 + 0.15 * rng.normal(size=90)})
    return fl.LassoModel(
        model_type=fl.LassoModelType.HIERARCHICAL_CLUSTER_GROUP_LASSO,
        n_clusters=2,
        reg_lambda=1e-3,
        warmup_period=12,
    ).fit(x=x, y=y)
```

`clusters_`, `linkage_` and `cutoff_` hold the partition and its dendrogram. See
[cluster discovery](cluster_discovery.md) and [group penalties](group_penalties_hcgl_fcgl.md).

### Rolling partitions that ignore later data

`compute_rolling_smoothed_clusters` truncates the panel at every estimation date; changing every
observation after the last date leaves the partitions unchanged, which the recipe checks. See
[causal smoothing of rolling clusters](rolling_cluster_smoothing.md); persistent names across
dates are the subject of the [offline cluster lineage](cluster_lineage.md), which is not causal.

### Covariance assembly

```python
def assembled_covariance() -> tuple[pd.DataFrame, np.ndarray]:
    """B Sigma_F B' + D from a snapshot, and the same matrix by NumPy."""
    factor_covariance = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]],
                                     index=["growth", "rates"], columns=["growth", "rates"])
    loadings = pd.DataFrame([[1.0, 0.2], [0.4, -0.5]],
                            index=["asset_a", "asset_b"], columns=factor_covariance.columns)
    residual_variance = pd.Series([0.02, 0.03], index=loadings.index)
    snapshot = fl.CurrentFactorCovarData(
        x_covar=factor_covariance,
        y_betas=loadings,
        y_variances=pd.DataFrame({fl.VarianceColumns.RESIDUAL_VARS.value: residual_variance}),
    )
    independent = (loadings.to_numpy() @ factor_covariance.to_numpy() @ loadings.to_numpy().T
                   + np.diag(residual_variance.to_numpy()))
    return snapshot.get_y_covar(), independent
```

The container does not convert units: the factor covariance, loadings and residual variances must
share one frequency and scaling. See [factor covariance assembly](factor_covariance_assembly.md)
and [empirical residual correlation](empirical_residual_correlation.md).

## See also

- [Analytics gallery](analytics_gallery.md): every exhibit with its question, sample and script.
- [API reference](api.rst): every public name, grouped by the article that owns it.
- [Conventions and glossary](conventions.md).
