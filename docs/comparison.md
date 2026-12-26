---
myst:
  html_meta:
    description: >-
      Neutral, source-audited guidance for choosing between factorlasso, scikit-learn, skglm and
      groupyr for sparse regression workflows, with a dated decision matrix and primary sources.
---

# Choosing a sparse-regression workflow

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/factorlasso/commit/c05a3388f53a053282c22cb090e027846f9a498d)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

This page helps choose a workflow; it does not rank packages. Each project is preferable in at
least one common setting, and no popularity signal is used. Runtime depends on the design matrix,
penalty, tolerance and hardware, so the guide makes no cross-package speed claim.

FactorLasso does not implement the Factor-Lasso of Hansen and Liao (2019), [“The Factor-Lasso and
K-Step Bootstrap Approach for Inference in High-Dimensional Economic Applications”](https://doi.org/10.1017/S0266466618000245),
*Econometric Theory* 35, 465–509.

## Audit snapshot

The factorlasso column was rechecked against **1.0.0 on 2026-10-03**. The competitor columns
retain the source audit of **2026-08-16** against the
[scikit-learn stable documentation](https://scikit-learn.org/stable/) published on that date,
[skglm 0.5](https://pypi.org/project/skglm/0.5/) and
[groupyr 0.3.4](https://pypi.org/project/groupyr/0.3.4/). The released skglm and groupyr source
distributions were inspected where their hosted API documentation did not match the latest
release. In particular, skglm's main documentation identifies itself as development
documentation, and groupyr's hosted manual still identifies itself as 0.3.2. Those manuals are
cited only where the released source preserves the described contract.

The factorlasso column includes OLS prior centres, individual prior bounds, per-response loss
normalisation and empirical residual correlation. The competitor columns describe the dated
releases above; they are not a claim about later releases.

The historical licence cell below describes factorlasso 1.0.0. The licence-only
`1.0.4.post1` release uses [MIT](https://github.com/ArturSepp/factorlasso/blob/main/LICENSE);
the older GPL releases and this dated comparison are unchanged.

## Choose by task

- Choose **scikit-learn** for standard Lasso or Elastic Net inside its pipelines, preprocessing,
  model-selection and metadata-routing ecosystem. Its `Lasso` supports one or multiple targets;
  `MultiTaskLasso` is the separate choice when all tasks should share selected features.
- Choose **skglm** when a standard or custom sparse generalized-linear objective fits its modular
  datafit, penalty and working-set solver architecture. Its released estimators cover standard,
  weighted, grouped and multi-task objectives as separate APIs.
- Choose **groupyr** when the central requirement is sparse group lasso over predefined,
  non-overlapping feature groups, including its dedicated regression or classification
  cross-validation workflow.
- Choose **factorlasso** when responses are the grouped objects and the workflow must combine
  response-specific histories, element-wise coefficient constraints or priors, group discovery,
  time-weighted estimation, residual diagnostics and factor-covariance assembly.

## Decision matrix

The word *group* is not interchangeable across these projects. In skglm and groupyr, a group is a
partition of predictor columns in a single-response group penalty. In factorlasso, HCGL and FCGL
group response rows and apply structure across their coefficient vectors.

| Question | factorlasso 1.0.0 | scikit-learn (2026-08-16 audit) | skglm 0.5 | groupyr 0.3.4 |
|---|---|---|---|---|
| Workflow fit | Sparse multi-output factor models plus residual and covariance analysis. | General-purpose supervised-learning workflows around standard linear estimators. | Modular sparse generalized-linear objectives and specialized solvers. | Sparse group lasso regression and classification with predefined feature groups. |
| Constraint and prior expressiveness | Each coefficient can be non-negative, non-positive, fixed at zero or free; penalties may shrink to supplied or OLS-derived priors, with optional individual prior bounds in the constrained modes. | `Lasso(positive=True)` applies blanket non-negativity for a single target. The surveyed Lasso APIs do not take an element-wise sign matrix or a nonzero shrinkage target. | `Lasso` and `GroupLasso` offer blanket positivity; weighted penalties and modular constraint penalties are available. The released estimator APIs do not accept factorlasso's response-by-factor sign or prior matrices. | `SGL` mixes feature-level L1 and group L2 penalties. Its released constructor has no coefficient-sign or prior-centre parameter. |
| Grouping geometry | Supplied or discovered groups of response rows; HCGL, FCGL, cooperative, group and sparse-group penalties are available. | `MultiTaskLasso` groups the coefficients for one predictor across targets, creating shared feature support; `Lasso` has no feature-group assignment parameter. | `GroupLasso` partitions predictor columns for one target. `MultiTaskLasso` is a separate estimator with shared feature support across tasks. | `groups` is a list of non-overlapping predictor-column index arrays; `l1_ratio` mixes within-feature and whole-group sparsity. |
| Multiple outputs | One fit estimates the full response-by-factor matrix and allows response-specific masks, constraints and priors. | `Lasso` accepts multiple targets independently; `MultiTaskLasso` couples their support with an L21 penalty. | `MultiTaskLasso` accepts a target matrix. Released `GroupLasso` is single-output, so the grouped and multi-task contracts are not combined in that estimator. | Released `SGL` and `SGLCV` validate a one-dimensional target. |
| Observation weights and missing values | EWMA weights and response-specific missing-value masks support ragged histories; loss normalisation uses the panel row count by default or each response's valid weight mass. UniLasso keeps its unweighted stage-two loss. | `Lasso.fit` accepts sample weights, but the surveyed Lasso estimators require finite input; missing values need preprocessing. `MultiTaskLasso.fit` has no sample-weight parameter. | `WeightedQuadratic` can express observation weights in the modular API. Released estimators use finite-array validation, so missing values need preprocessing. | The released `SGL` fit API has no sample-weight parameter and uses finite, single-output validation; missing values need preprocessing. |
| Covariance assembly | `CurrentFactorCovarData` assembles the factor covariance from aligned loadings, factor and residual estimates; optional empirical residual correlation supports partial retention. | The surveyed regression estimators return coefficients and predictions, not this factor covariance decomposition. | The surveyed regression estimators do not return this decomposition. skglm's separate `GraphicalLasso` estimates a sparse precision matrix, which is a different workflow. | The surveyed estimators return coefficients and predictions, not a factor covariance decomposition. |
| Model selection | Time-series cross-validation can select by prediction or residual-diagonality criteria. | Dedicated CV estimators and generic model-selection tools include `TimeSeriesSplit`. | Regularization paths and warm starts are exposed; generic scikit-learn model selection can wrap compatible estimators. | `SGLCV` and `LogisticSGLCV` support grid or sequential model-based optimization. |
| Solver and runtime trade-off | CVXPY expresses heterogeneous constraints and priors, with modeling and solver overhead that should be measured for the intended problem. | Coordinate descent is specialized for the standard Lasso-family objectives it exposes. | Working sets, coordinate or block-coordinate solvers and Numba target sparse objectives; custom compositions must satisfy the solver, datafit and penalty contracts. | Proximal-gradient optimization is delegated to `copt`; warm starts accelerate its grid path, while Bayesian tuning does not use the same path order. |
| API interoperability | Provides `fit`, `predict`, `score` and parameter methods following scikit-learn conventions without making scikit-learn a runtime dependency. | Defines the native estimator, pipeline, model-selection and metadata-routing contracts. | Estimators follow scikit-learn conventions and depend on scikit-learn. | Estimators follow scikit-learn conventions and depend on scikit-learn. |
| Core runtime dependencies | NumPy, pandas, SciPy, CVXPY and openpyxl. | NumPy, SciPy, joblib, threadpoolctl and Narwhals in the audited release metadata. | NumPy, SciPy, Numba and scikit-learn. | NumPy, SciPy, scikit-learn, copt, scikit-optimize and tqdm. |
| License | GPL-3.0-or-later. | BSD 3-Clause. | BSD 3-Clause. | BSD 3-Clause. |

## Primary-source ledger

The following sources support the competitor cells above. Absence claims are deliberately scoped
to the named released estimators, not to every extension a user could write.

**scikit-learn**

- The [Lasso API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
  documents its objective, coordinate-descent solver, `positive` flag, target shapes and
  sample-weighted `fit`.
- The [MultiTaskLasso API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.MultiTaskLasso.html)
  documents the L21 objective, target matrix and shared-support coefficient shape.
- The official [NaN-support list](https://scikit-learn.org/stable/modules/impute.html#estimators-that-handle-nan-values)
  does not include either Lasso estimator; the same guide documents preprocessing alternatives.
- The [project metadata](https://pypi.org/project/scikit-learn/) supports the dependency and
  BSD 3-Clause rows.

**skglm**

- The [0.5 release artifacts](https://pypi.org/project/skglm/0.5/) define the audited `Lasso`,
  `WeightedLasso`, `MultiTaskLasso`, `GroupLasso`, `WeightedQuadratic` and `GraphicalLasso`
  contracts and the release dependencies.
- The official [API index](https://contrib.scikit-learn.org/skglm/api.html) describes the modular
  datafits, penalties and solvers, but labels itself development documentation. This guide uses
  it only for contracts also present in the 0.5 release artifacts.
- The [skglm paper](https://www.jmlr.org/papers/v26/24-0008.html) describes its working-set and
  coordinate-descent architecture. No benchmark result from the paper is turned into a runtime
  claim here.
- The [0.5 project metadata](https://pypi.org/project/skglm/0.5/) records its BSD 3-Clause license.

**groupyr**

- The [0.3.4 release artifacts](https://pypi.org/project/groupyr/0.3.4/) define the audited `SGL`
  and `SGLCV` signatures, finite single-output validation, dependencies and license.
- The official [groupyr guide](https://nrdg.github.io/groupyr/) documents predefined feature
  groups, the sparse-group mixing parameter, scikit-learn workflow, grid paths, Bayesian tuning
  and the `copt` solver. The hosted guide says 0.3.2; these cited contracts remain present in the
  inspected 0.3.4 release.

## Boundary of the comparison

The comparison covers released public workflows, not every objective that could be assembled by
extending a package. It excludes download counts, repository stars, maintainer-activity labels,
maximum feature-count estimates and unreplicated speed multipliers. The three alternative
projects are documentation and benchmark references only; factorlasso does not add them as
runtime dependencies.

If a source or release changes a cell, please open a
[correction issue](https://github.com/ArturSepp/factorlasso/issues) with the project version and a
primary-source link.
