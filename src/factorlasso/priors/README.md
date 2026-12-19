# Choose and inspect a loading prior

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

A **target** tells the penalty where to pull a loading. A **constraint** limits feasible
loadings. A **weight** changes the strength of shrinkage. Start with
[one loading under four choices](../../../examples/prior_decisions.py) and the
[model capability table](../linear_model/README.md).

```python
from factorlasso import LassoModel
from factorlasso.priors import derive_sign_constraints, map_expert_factor_priors
```

| Intent | Input | Inspect after fitting |
|---|---|---|
| Supply a centre | `factors_beta_prior`, indexed like `coef_` | `penalty_centre_` and `coef_`. With OLS enabled, a missing override retains the automatic target. |
| Choose a centre from data | `apply_ols_prior=True` | `ols_betas_`, `ols_r2_` and `ols_beta_prior_`. The default selects the highest weighted univariate R². |
| Name one or two factors | `factor_for_prior` with OLS, optionally from [expert mapping](_expert_map.py) | `effective_factor_for_prior_`, `named_set_diagnostics_` and the mapping’s `.audit` when used. |
| Set signs or exclusions | `auto_sign_constraints`, `factors_beta_loading_signs`, `excluded_factors` | Compare `detected_signs_`, `derived_signs_` and `excluded_factor_mask_`. `auto_sign_excluded_factors` removes only automatic constraints. |
| Impose an expert bound | OLS with standard-error slack, declared exposure budgets or peer budgets | `prior_lower_bounds_`, `prior_upper_bounds_`, `prior_bound_diagnostics_` and `budget_sources_`. |
| Adapt shrinkage | Enable automatic signs and `auto_sign_adaptive_weights` | `sign_penalty_weights_` and `adaptive_sign_method_`. Adaptive evidence remains single-factor even when the hard gate is multi-factor. |

## Why did a loading change?

For ordinary least squares (OLS) targets, compare `ols_beta_prior_` with
`effective_beta_prior_`. A nonzero target can override an automatic sign. An incompatible
explicit sign clears an OLS target without reallocating it. A named factor cannot also
be hard-excluded. [Follow the precedence rules](../../../docs/sign_constraints_and_priors.md).

An explicit-only fit leaves `effective_beta_prior_` empty. On the OLS route it records
the target before any recentring on an expert floor. In 1.4.0, `penalty_centre_`
shows the final response-by-factor target in either case. Cells without targets
have centre zero. Ridge and UniLasso report `None`.

In the [peer-budget example](../../../examples/docs/expert_inputs.py), fund0’s selected
slope of 1.14 becomes 1.00 under `PriorBoundCentre.FLOOR`. Compare the two columns
with the [fitted loadings](../linear_model/_estimator.py). The second fit uses
`PriorBoundCentre.PRIOR` to leave the target at 1.14. The penalty is zero in
this example. Both fitted loadings agree with least squares to the precision shown.

Use `BudgetRule` for the source of slack and `PriorBoundScope` for eligibility.
For automatic signs, choose `AutoSignMethod` and the marginal `SignVariance`.
The joint rule uses [UnidentifiedPolicy](../utils/README.md) when evidence is missing.

## Implementation

| Source | Responsibility |
|---|---|
| [OLS targets](_ols.py) | Univariate selection, joint fits and incompatible cells |
| [Mapping](_expert_map.py) | Convert descriptions or overrides to factor labels and record why |
| [Signs](_signs.py) and [conditional signs](_conditional_signs.py) | Single-factor evidence, weights and the joint sign gate |
| [Bounds](_bounds.py) and [budgets](_budget_modes.py) | Bound statistics, named-pair conditioning and peer budgets |
| [Inference](_inference.py) and [risk](_risk.py) | Separate interval and two-factor risk analyses |
| [Restrictions](../linear_model/_restrictions.py) and [preparation](../linear_model/_preparation.py) | Combine these inputs for each fit |

[Compare automatic and joint targets](../../../docs/prior_targets.md) ·
[Expert inputs](../../../docs/expert_inputs.md) · [Prior inference](../../../docs/prior_inference.md) ·
[Package map](../README.md)
