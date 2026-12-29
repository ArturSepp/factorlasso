# Choose a linear model

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

[LassoModel](_estimator.py) fits labelled responses to common factors. Start with the
[mode definitions](_types.py), a [first fit](../../../examples/docs/completed_estimator.py)
or the [prior guide](../priors/README.md).

```python
from factorlasso.linear_model import LassoModel, LassoModelType
```

| `LassoModelType` | What the penalty or fit does | Response groups | Hard signs and bounds | Prior centre | Shared path¹ |
|---|---|---|---|---|---|
| `LASSO` (default) | Select individual loadings | None | Yes | Yes | No |
| `RIDGE` | Dense squared-L2 baseline | None | No | Zero only | No |
| `UNILASSO` | Combine univariate fits in a second stage | None | No | No | No |
| `GROUP_LASSO` | Penalise each response row | Supply `group_data` | Yes | Yes | Yes |
| `HIERARCHICAL_CLUSTER_GROUP_LASSO` (HCGL) | Penalise each response row | Discover or pass `external_clusters` to fit | Yes | Yes | Yes |
| `FACTOR_CLUSTER_GROUP_LASSO` (FCGL) | Select a factor jointly across a cluster | Discover or pass `external_clusters` to fit | Yes | Yes | Yes |
| `COOPERATIVE_GROUP_LASSO` | Penalise positive and negative deviations separately | Supply `group_data` | No | Yes | No |
| `COOPERATIVE_CLUSTER_GROUP_LASSO` | Same soft sign coherence | Discover | No | Yes | No |

¹ `fit_reg_lambda_path` works for every mode. The three shared paths reuse a group problem.
They refit each point for a single response or a penalty-dependent cluster-mean budget.

**HCGL or FCGL?** With the same groups, hierarchical clustering group LASSO (HCGL) shrinks
each response’s row. Factor-cluster group LASSO (FCGL) shrinks one factor across a cluster.
[Compare them on one panel](../../../examples/docs/group_penalties_hcgl_fcgl.py).
Choose `GroupPenalty.NORMALIZED` or `GroupPenalty.YUAN_LIN` for group-size scaling.
`l1_weight` mixes in cellwise sparsity. `LossNormalization.SAMPLE` divides the loss by
the number of rows and `LossNormalization.WEIGHT_SUM` uses each response’s valid weight
mass. Both enums are available in 1.4.0. The original strings still work.

## Fit and inspect

- Align dates in `x` (factors) and `y` (responses). After `model.fit(x, y)`, check `summary()`,
  `coef_` (responses × factors), `penalty_centre_`, `valid_mask_` and `estimation_result_.r2`.
- Inspect `clusters_` and `derived_signs_` where available. `plot_signs()` requires Matplotlib.
- Read `estimation_result_.residual_var` for the selected variance estimate.
  To use the conditional bootstrap, set `residual_variance_estimator="effective_dof"`
  and pass each fit only the data and prior information available on that date.
  [Variance methods and assumptions](../../../docs/sparse_factor_model.md)
- With demeaning, `predict(x)` adds `alpha_const_`. [Compare it with the residual diagnostic
  `intercept_`](../../../examples/alpha_const_vs_intercept.py). [Nowcasting](../../../docs/residual_alpha_nowcasting.md)
  uses `stat_alpha` on future dates. `score(x, y)` reports mean response R².
- Reuse specifications with `get_params()`, `set_params()` and an unfitted `copy()`.
  [Select a penalty](../../../docs/penalty_selection.md) on expanding training windows.

## Implementation

| Source | Responsibility |
|---|---|
| [Estimator](_estimator.py) and [types](_types.py) | Public class, modes, capabilities and result objects |
| [Residual bootstrap](_effective_dof.py) | Estimate the remaining fraction of innovation variance with joint refits |
| [Settings](_settings.py) and [preparation](_preparation.py) | Validate settings, form groups and assemble solver inputs |
| [Exclusions](_exclusions.py) and [restrictions](_restrictions.py) | Combine targets, signs, weights and bounds |
| [Dispatch](_dispatch.py) and [state](_state.py) | Select the objective and store an independent fit at each penalty |
| [Inspection](_inspection.py) and [nowcast](_nowcast.py) | Summaries, sign plots and future responses |
| [Pooled shrinkage](_pooled_shrinkage.py), [bootstrap](_bootstrap.py) and [test inversion](_test_inversion.py) | Separate analyses exported alongside the estimator |

## Solver implementations

Import the [public solver functions](__init__.py) from `factorlasso.linear_model`.

| Source | Responsibility |
|---|---|
| [Common](_solvers/common.py) | Loss weights, constraints, fallback and diagnostics |
| [LASSO](_solvers/lasso.py) | Cellwise L1 penalty |
| [Group LASSO](_solvers/group_lasso.py) | Row and cluster-factor objectives and shared paths |
| [Cooperative](_solvers/cooperative.py) | Soft sign coherence within blocks |
| [UniLasso](_solvers/unilasso.py) | Univariate fits and a second-stage combination |
| [Ridge](_solvers/ridge.py) | Internal zero-centred squared-L2 baseline |

[Package map](../README.md) · [Sparse factor model](../../../docs/sparse_factor_model.md)
