---
myst:
  html_meta:
    description: >-
      factorlasso documentation: sparse multi-output factor models in Python with cell-level
      sign constraints, prior-centred shrinkage, clustered group penalties, residual diagnostics
      and factor covariance assembly, with methods, runnable examples and reproducible exhibits.
---

# FactorLasso

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/factorlasso/commit/01d87fd8542897d6157b8b3ffb250d6240ae5e9a)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

FactorLasso estimates how multiple responses depend on a common set of factors.
You can constrain individual loadings, shrink them towards prior values and select
factors jointly for groups of responses.

## Start here

- [Getting started](getting-started.md)
- [Choose a model](#model-and-estimation)
- [Choose a prior](#signs-and-priors)
- [Illustrative examples](task-guides.md)
- [Analytics gallery](analytics_gallery.md)
- [What's new](#whats-new)

Follow the [quickstart](quickstart.md) from penalty selection to a covariance matrix,
or [inspect a fitted model](completed_estimator.md). The [glossary](conventions.md)
explains the units, data shapes and sign conventions.

## What's new

In 2.0, pass every `LassoModel` setting after `reg_lambda` by keyword.
The model and both selectors raise `TypeError` if you supply fitted
attributes at construction, even when their value is `None`.
`dataclasses.replace` returns an unfitted instance. Call `fit` again
before prediction or scoring.
See the [2.0 migration guide](https://github.com/ArturSepp/factorlasso/blob/main/COMPATIBILITY.md#upgrading-to-20)
and [example sources](https://github.com/ArturSepp/factorlasso/tree/main/examples).

The development docs link to source files on `main`. Stable and numbered builds
link to the corresponding tag. See the [release notes](https://github.com/ArturSepp/factorlasso/releases/latest)
and [versions and compatibility](#versions-and-compatibility).

<a id="what-s-new-in-1-4-2"></a>
<a id="whats-new-in-142"></a>

<a id="what-s-new-in-1-4-1"></a>
<a id="whats-new-in-141"></a>

Browse the [43 offline examples](task-guides.md#scripts-by-article) by question
or explore the [22 gallery figures](analytics_gallery.md) with the code behind each result.

<a id="what-s-new-in-1-4-0"></a>
<a id="whats-new-in-140"></a>

## Explore the estimators

**Why did a loading move?** Compare `model.penalty_centre_` with `model.coef_` after
fitting. In the [four-fit example](../examples/prior_decisions.py), naming Style as the
prior factor raises its fitted loading from 0.10 to 0.20. A hard constraint then fixes
it at zero with the same data.

**Which settings can I choose?** Eight enums cover penalties, loss normalisation,
signs and prior settings. Try [group scaling](group_penalties_hcgl_fcgl.md) with
`GroupPenalty.YUAN_LIN` or [weight normalisation](ewma_weighting_and_ragged_histories.md)
with `LossNormalization.WEIGHT_SUM`. Existing strings and defaults still work.

**Four worked examples**

- [Conditional pooled signs](conditional_pooled_signs_theory.md) explains when a joint fit reverses a marginal sign.
- [Hierarchical pooling](hierarchical_pooling.md) shows how correlated errors change estimates of related means.
- [Production bootstrap](production_bootstrap.md) compares two ranges from the same portfolio refits.
- [Production test inversion](production_test_inversion.md) tests a fitted loading and zero as competing values.

## The model in one picture

For $T$ dates, $M$ factors and $N$ responses, factorlasso estimates the $N \times M$ loading
matrix $\beta$ of

$$
Y_t = \alpha + \beta X_t + \varepsilon_t, \qquad \Sigma_y = \beta \Sigma_x \beta^{\top} + D,
$$

where $\Sigma_x$ is the factor covariance and $D$ the residual covariance. The estimation runs
through the steps below; each has an article.

```mermaid
flowchart TB
    subgraph fit ["Estimate the loadings"]
        direction LR
        A["Return panels"] --> B["EWMA weights<br/>and masks"] --> C["Signs and<br/>prior centres"] --> D["Penalty geometry<br/>LASSO, HCGL, FCGL"]
    end
    subgraph use ["Select, test and assemble"]
        direction LR
        E["Penalty<br/>selection"] --> F["Residual<br/>diagnostics"] --> G["Factor<br/>covariance"]
    end
    K["Clusters of responses"] --> fit
    fit --> use
```

In words: the return panels are weighted and masked; derived or supplied signs and prior centres
constrain the problem; the penalty geometry pools evidence across clusters of responses; the
penalty strength is selected on held-out data; the residuals are tested for leftover common
structure; and the covariance is assembled from the fitted loadings.

| Step of the diagram | Articles |
|---|---|
| Return panels | [Installation and first fit](getting-started.md), [quickstart](quickstart.md) |
| EWMA weights and masks | [EWMA weighting and ragged histories](ewma_weighting_and_ragged_histories.md) |
| Signs and prior centres | [Sign constraints and priors](sign_constraints_and_priors.md), [gated sign derivation](gated_cluster_pooled_signs.md), [prior targets](prior_targets.md), [adaptive weights](adaptive_penalty_weights.md) |
| Penalty geometry | [Sparse factor model](sparse_factor_model.md), [group penalties](group_penalties_hcgl_fcgl.md), [cooperative LASSO](cooperative_lasso.md), [UniLasso](unilasso.md) |
| Clusters of responses | [Cluster discovery](cluster_discovery.md), [common-mode removal](common_mode_removal.md), [rolling smoothing](rolling_cluster_smoothing.md), [stability statistics](cluster_stability_and_pooled_scoring.md), [lineage](cluster_lineage.md) |
| Penalty selection | [Regularisation path and penalty selection](penalty_selection.md) |
| Residual diagnostics | [Residual diagnostics](residual_diagnostics.md) |
| Factor covariance | [Factor covariance assembly](factor_covariance_assembly.md), [centred EW variance](centred_ew_variance_in_factor_covariance.md), [empirical residual correlation](empirical_residual_correlation.md), [residual-alpha nowcasting](residual_alpha_nowcasting.md) |

## Model and estimation

Use LASSO to select individual loadings or ridge to keep a dense fit. If responses
share structure, [compare group penalties](../examples/docs/group_penalties_hcgl_fcgl.py)
on the same data. The [model guide](https://github.com/ArturSepp/factorlasso/blob/main/src/factorlasso/linear_model/README.md)
compares all eight modes, including which support hard constraints and prior targets.

- [Sparse multi-output factor model](sparse_factor_model.md): the model, the weighted loss, the
  L1 penalty, the economic intercept and the solver contract.

- [EWMA weighting, ragged histories and loss normalisation](ewma_weighting_and_ragged_histories.md):
  spans, half-lives and effective sample size, per-response histories, and how the two loss
  normalisations shrink a short history.

## Signs and priors

A target sets where the penalty pulls a loading. A bound restricts the values a
loading can take. A weight controls how strongly the penalty acts. The
[prior guide](https://github.com/ArturSepp/factorlasso/blob/main/src/factorlasso/priors/README.md)
maps each choice to its inputs and fitted diagnostics.

- [Expert inputs](expert_inputs.md) explains how to set exposure budgets and bounds.
- [Prior uncertainty](prior_inference.md) measures conditional risk when a floor binds.

- [Sign constraints and prior-centred penalties](sign_constraints_and_priors.md): the cell-level
  sign matrix, the prior-centred penalty and the two limits of the penalty strength.
- [Gated cluster-pooled sign derivation](gated_cluster_pooled_signs.md): signs estimated from
  pooled univariate slopes within response clusters, and the noise-floor gate that abstains on
  weak evidence.
- [Conditional pooled signs: fixed-group Gaussian theory](conditional_pooled_signs_theory.md):
  joint-regression geometry, false-exclusion and sign-clipping risks under known Gaussian
  parameters; additive development analytics with explicit estimator-scope limits.
- [Prior targets: automatic and mapped OLS centres](prior_targets.md): where the centres come
  from, why a marginal slope can point the wrong way, and how a centre's sign overrides a
  detected sign.

- [Adaptive penalty weights](adaptive_penalty_weights.md): cell penalties scaled by the
  strength of the univariate evidence, and their aggregation into group and block weights.

## Structured penalties

- [Group penalties: HCGL, sparse-group and FCGL](group_penalties_hcgl_fcgl.md): supplied and
  discovered groups, row-grouped and cluster-by-factor penalties and the sparse-group mix.

- [Cooperative LASSO](cooperative_lasso.md): a block penalty on the positive and negative
  parts of each cluster-by-factor block, which favours sign-coherent clusters without imposing
  signs.

- [UniLasso](unilasso.md): two-stage univariate-guided regression, in which each loading keeps
  the sign of its univariate slope or is zero.

## Selection and diagnostics

- [Production factor-model bootstrap](production_bootstrap.md) compares stability
  ranges from joint portfolio refits.
- [Production test inversion](production_test_inversion.md) tests a candidate loading
  and explains when the covariance model needs independent calibration.
- [Hierarchical pooling](hierarchical_pooling.md) shows how correlated measurement
  errors change estimates of related means.
- [Weighted regression and mean inference](weighted_inference.md): reusable WLS statistics,
  classical versus HC/HAC standard errors, EWMA effective sample size, coefficient contrasts
  and normal, Gaussian/AR1 or experimental bootstrap interval calibration.

- [Residual diagnostics for strict factor structure](residual_diagnostics.md): the sphericity
  statistic, the Marchenko–Pastur edge, missing-factor components and effective sparsity.

- [Regularisation path and penalty selection](penalty_selection.md): expanding-window
  selection by held-out $R^2$ and by held-out residual diagonality, and the path solver.

## Clusters

- [Cluster discovery](cluster_discovery.md): the dependence measure, the distance transform, Ward
  linkage and the dendrogram cut, and which settings carry over between panels.

- [Dominant common-mode removal](common_mode_removal.md): removing the largest eigencomponent
  before discovery, when it restores sectors hidden by a market factor and when it removes one.

- [Causal smoothing of rolling clusters](rolling_cluster_smoothing.md): why re-estimated
  partitions churn, the hold, partition-bonus and similarity-EWMA smoothers, and their lag.

- [Cluster stability statistics and stability-pooled scoring](cluster_stability_and_pooled_scoring.md):
  causal co-association weights for rolling partitions, and within-cluster scores whose variance
  is pooled where membership is unstable.

- [Offline cluster lineage](cluster_lineage.md): persistent track identities for rolling risk
  clusters, lineage events and track labels, as a reporting overlay with look-ahead.

## Covariance and forecasts

- [Conditional uncertainty of residual alpha](alpha_uncertainty.md) quantifies uncertainty in the residual mean.

- [Factor covariance assembly](factor_covariance_assembly.md): the two covariance containers,
  residual variance, model volatilities and the unit contract on their inputs.

- [Centred EW variance in a factor covariance](centred_ew_variance_in_factor_covariance.md)
  shows how the choice of residual variance changes the diagonal of the assembled matrix.

- [Empirical residual correlation](empirical_residual_correlation.md): a residual correlation
  estimated from available pairs on a common grid, its availability date, and the residual block
  $D = S[(1 - \rho) I + \rho R]S$.

- [Residual-alpha nowcasting](residual_alpha_nowcasting.md): the factor component of realised
  factor returns plus the terminal EWMA mean of the residuals, its fail-closed rules and its
  noise.

## Applications

Case studies report the evidence of the research papers in context: the study design, the
configuration, the paper's exhibits, and what the study does and does not show.

- [Credit attribution in a multi-asset ETF factor model](app_multi_asset_credit_attribution.md):
  with Credit and Equity factors 0.84 correlated, shrink-to-zero penalties move bond funds' credit
  exposure into Equity, and prior-centred penalties keep it (JSS paper, Sections 5.5 and 6).

- [Sign pooling beyond finance: yeast eQTL](app_sign_pooling_genomics.md): training-only
  screening, clustering and tuning on 64 MAPK genes show a prediction cost from pooled exclusion
  and limited support stability. Archived descriptive figures do not validate biological signs
  or hotspot discoveries (sign-pooling paper, Section 5).

- [From loadings to portfolio risk and capital market assumptions](app_portfolio_risk_models.md):
  one loading matrix drives the risk model and the expected returns of a multi-asset portfolio,
  with the MATF-CMA audit of the CMAs (ROSAA and MATF-CMA papers).

## Implementation and reference

The [package map](https://github.com/ArturSepp/factorlasso/blob/main/src/factorlasso/README.md)
links each subpackage to a runnable example. FactorLasso follows scikit-learn
conventions and has no core dependency on sibling packages.
[FactorModels](https://github.com/ArturSepp/tradablefactors) uses it for the
financial factor-model pipeline.

- [Software design](software_design.md): the module layers, the data flow of a fit and of a
  rolling estimation, the scikit-learn boundary and the dependency surface.
- [scikit-learn interoperability](interoperability.md): what the estimator guarantees to
  scikit-learn tools, and what it deliberately does not.
- [Choosing a sparse-regression workflow](comparison.md): a dated, source-audited comparison with
  scikit-learn, skglm and groupyr.
- [Research papers and replication](scientific-replication.md): the papers behind the methods,
  their status and how to reproduce them.
- [API reference](api.rst): every public name, grouped by the article that explains it, and the
  `LassoModel` parameters by topic.
- [Documentation standard](documentation_standard.md): article structure, notation, citations,
  executable examples and exhibit provenance.

## Research papers

The methods are described in the following papers. The
[research papers page](scientific-replication.md) lists which article uses which paper and how to
reproduce each one.

- Sepp, A. (2026). [*A Sign-Guided Lasso for Multi-Response Regression with Correlated Predictors*](https://arxiv.org/abs/2612.42943).
  Working paper, arXiv:2612.42943.
- Sepp, A. and Kastenholz, M. A. (2026). *factorlasso: Sparse Multi-Output Regression with
  Cluster-Grouped Sign Constraints in Python*. Submitted to the Journal of Statistical Software.
- Sepp, A. and Kastenholz, M. A. (2026). *Gated Cluster-Pooled Sign Constraints for Multi-Output
  Sparse Regression*. Revised working manuscript; prepared for Computational Statistics.
- Sepp, A. (2026). *Exposure-budget floors for factor loadings under correlated factors*.
  Working paper of 2 October 2026; link to be added.
- Sepp, A., Ossa, I. and Kastenholz, M. (2026). *Robust Optimization of Strategic and Tactical
  Asset Allocation for Multi-Asset Portfolios*.
  [The Journal of Portfolio Management, 52(4), 86–120](https://www.pm-research.com/content/iijpormgmt/52/4/86).
- Sepp, A., Hansen, E. H. and Kastenholz, M. (2027). *Capital Market Assumptions and Strategic Asset
  Allocation Using Multi-Asset Tradable Factors*. [*The Journal of Portfolio Management*](https://doi.org/10.3905/jpm.2026.108), forthcoming.
  [SSRN supplement 6785958](https://ssrn.com/abstract=6785958).

Four further working papers use factorlasso; they are listed with their status on the
[research papers page](scientific-replication.md).

## Versions and compatibility

[Stable](https://factorlasso.readthedocs.io/en/stable/) follows the release selected
by Read the Docs. [Latest](https://factorlasso.readthedocs.io/en/latest/) follows
`main` and may include changes ahead of PyPI. Check the build version at the top
of each page against your installation. To reproduce a result, use the
[versioned documentation](https://factorlasso.readthedocs.io/en/stable/)
and [matching scripts](https://github.com/ArturSepp/factorlasso/tree/main/examples).
The [changelog](https://github.com/ArturSepp/factorlasso/blob/main/CHANGELOG.md)
records changes across versions.

| Capability or spelling used | Version to use |
|---|---|
| Original sparse fits, selection, priors and generic inference examples | [1.0.4 sources](https://github.com/ArturSepp/FactorLasso/tree/v1.0.4/examples) with 1.0.4 |
| Production bootstrap and conditional test inversion | 1.0.5 or later for the core APIs. The current bootstrap script uses 1.4.0 enums. |
| Ridge, conditional sign risk and pooled loading shrinkage | 1.0.7 or later |
| `single_factor_sign_guided` and `multi_factor_sign_guided` in the current examples | 1.1.0 or later |
| Dated covariance requests, residual shrinkage and joint influence covariance | 1.3.0 or later |
| `penalty_centre_` and enum choices for penalties, loss, signs and bounds | 1.4.0 or later |

The [compatibility policy](https://github.com/ArturSepp/FactorLasso/blob/main/COMPATIBILITY.md)
covers existing root `__all__` names, signatures, defaults, return contracts and fitted
attributes. Numerical corrections are documented in the changelog. Version 1.0 removed legacy
flat modules; use package-root or documented public subpackage imports.

FactorLasso is [MIT licensed](https://github.com/ArturSepp/FactorLasso/blob/main/LICENSE)
from `1.0.4.post1`; earlier GPL releases retain their original terms.
Dependencies retain their own licences. The
[retained notices](https://github.com/ArturSepp/FactorLasso/blob/main/NOTICE)
describe source attribution and scope.
It has no core dependency on QIS or OptimalPortfolios.

Each HTML build provides a Markdown index of its pages and public API. Follow
the index link in the version banner to find `llms.txt` and `llms-api.txt`.

## Project resources

- [PyPI package](https://pypi.org/project/factorlasso/) and
  [source repository](https://github.com/ArturSepp/factorlasso).
- [Issue tracker](https://github.com/ArturSepp/factorlasso/issues) and
  [contributor guide](https://github.com/ArturSepp/factorlasso/blob/main/CONTRIBUTING.md).
- [Compatibility policy](https://github.com/ArturSepp/factorlasso/blob/main/COMPATIBILITY.md) and
  [changelog](https://github.com/ArturSepp/factorlasso/blob/main/CHANGELOG.md).
- [License](https://github.com/ArturSepp/factorlasso/blob/main/LICENSE): MIT from `1.0.4.post1`.

<!-- The sidebar mirrors the grouped links above. Keep each document in one toctree. -->

```{toctree}
:hidden:
:maxdepth: 1
:caption: Start here

Getting started <getting-started>
Illustrative examples <task-guides>
Analytics gallery <analytics_gallery>
quickstart
completed_estimator
conventions
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Model and estimation

sparse_factor_model
ewma_weighting_and_ragged_histories
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Signs and priors

sign_constraints_and_priors
gated_cluster_pooled_signs
conditional_pooled_signs_theory
prior_targets
expert_inputs
prior_inference
adaptive_penalty_weights
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Structured penalties

group_penalties_hcgl_fcgl
cooperative_lasso
unilasso
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Selection and diagnostics

weighted_inference
production_bootstrap
production_test_inversion
hierarchical_pooling
residual_diagnostics
penalty_selection
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Clusters

cluster_discovery
common_mode_removal
rolling_cluster_smoothing
cluster_stability_and_pooled_scoring
cluster_lineage
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Covariance and forecasts

factor_covariance_assembly
centred_ew_variance_in_factor_covariance
empirical_residual_correlation
residual_alpha_nowcasting
alpha_uncertainty
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Applications

app_multi_asset_credit_attribution
app_sign_pooling_genomics
app_portfolio_risk_models
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Implementation and reference

software_design
interoperability
comparison
Research papers and replication <scientific-replication>
api
documentation_standard
```
