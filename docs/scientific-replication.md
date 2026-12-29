---
myst:
  html_meta:
    description: >-
      The research papers behind factorlasso: citation titles taken from the LaTeX sources,
      publication status, the documentation articles each paper supports, and the distinction
      between public teaching examples and privately maintained replication workspaces.
---

# Research papers and replication

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/factorlasso/commit/c89cf6d380358d4744592feeccb6073d989bc004)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

Using the package and reproducing a paper are separate workflows. To use factorlasso, install it
and follow the [installation page](getting-started.md) and the [quickstart](quickstart.md); both
run offline on the supported API and need neither a paper checkout nor competitor packages. The
paper trees preserve frozen inputs, seeds, exhibit producers and additional toolchains. A paper's
review status is not a software stability claim, and reproducing a paper is not a prerequisite
for using the package.

## Papers

Each title below is the title in the paper's LaTeX source, and the documentation uses no other.
Methods are cited to these papers; the software itself is cited through
[CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

**Companion manuscripts and availability**

- Sepp, A. (2026). [*A Sign-Guided Lasso for Multi-Response Regression with Correlated Predictors*](https://arxiv.org/abs/2612.42943).
  Working paper, arXiv:2612.42943.
- Sepp, A. and Kastenholz, M. A. (2026). *factorlasso: Sparse Multi-Output Regression with
  Cluster-Grouped Sign Constraints in Python*. Submitted to the Journal of Statistical Software.
  Manuscript and replication workspace retained locally; not distributed here.
- Sepp, A. and Kastenholz, M. A. (2026). *Gated Cluster-Pooled Sign Constraints for Multi-Output
  Sparse Regression*. Revised working manuscript; prepared for Computational Statistics.
  Earlier public manuscript. The current forecasting revision and its replication
  workspace are maintained privately. The historical research bundle
  [10.5281/zenodo.21000294](https://doi.org/10.5281/zenodo.21000294) contains earlier experiments,
  not the current forecasting revision.
- Sepp, A. (2026). *Exposure-budget floors for factor loadings under correlated factors*.
  Working paper of 2 October 2026; link to be added.
  Manuscript and replication workspace retained locally; not distributed here.

**Archived precursor**

- Sepp, A. (2026). *Selecting Priors for Fixed-Income Factor Models: Validation and Capital Market
  Assumptions*. Archived working paper, revised 26 September 2026. Its former workspace has
  been retired and preserved in external local backups; it is not the current priors draft.

**Published and public working papers**

- Sepp, A., Ossa, I. and Kastenholz, M. (2026). *Robust Optimization of Strategic and Tactical
  Asset Allocation for Multi-Asset Portfolios*.
  [The Journal of Portfolio Management, 52(4), 86–120](https://www.pm-research.com/content/iijpormgmt/52/4/86).
  It introduced hierarchical clustering group LASSO (HCGL) for multi-asset covariance estimation.
- Sepp, A., Hansen, E. and Kastenholz, M. (2026). *Capital Market Assumptions and Strategic Asset
  Allocation Using Multi-Asset Tradable Factors*. [*The Journal of Portfolio Management*](https://www.pm-research.com/content/iijpormgmt/early/2026/12/24/jpm2026108).
  [SSRN supplement 6785958](https://ssrn.com/abstract=6785958).

**Working papers** (links to be added when the papers are posted)

- Sepp, A. (2026). *Rolling-Ward clustering: noise-calibrated stability for rolling
  correlation-based clusters*. Working paper; link to be added.
- Sepp, A. and Kastenholz, M. A. (2026). *Achievable Sharpe and Universe Selection: A Closed-Form
  Factor Decomposition*. Working paper; link to be added.
- Sepp, A. (2026). *Sparse equity factors: explanation, covariance and portfolio evidence*.
  Working paper; link to be added. This title is taken from the study report, because the study
  has no LaTeX manuscript yet.
- Sepp, A. (2026). *Model-Layer Attribution: Risk, Signal, and Integration Alpha*. Working paper;
  link to be added.

## Which article uses which paper

Articles cite a paper at the claim it supports, by section. A result from a paper is quoted with
its study design and is not restated as a general performance claim.

| Paper | Articles |
|---|---|
| JSS software paper | [Sparse multi-output factor model](sparse_factor_model.md), [EWMA weighting](ewma_weighting_and_ragged_histories.md), [group penalties](group_penalties_hcgl_fcgl.md), [prior targets](prior_targets.md), [credit attribution case study](app_multi_asset_credit_attribution.md), [sign derivation](gated_cluster_pooled_signs.md), [adaptive weights](adaptive_penalty_weights.md), [cooperative LASSO](cooperative_lasso.md), [UniLasso](unilasso.md), [penalty selection](penalty_selection.md), [cluster discovery](cluster_discovery.md) |
| Gated cluster-pooled sign constraints | [Sign constraints and prior-centred penalties](sign_constraints_and_priors.md), [gated cluster-pooled sign derivation](gated_cluster_pooled_signs.md), [cooperative LASSO](cooperative_lasso.md), [UniLasso](unilasso.md), [cluster discovery](cluster_discovery.md), [yeast eQTL case study](app_sign_pooling_genomics.md) |
| Exposure-budget floors for factor loadings under correlated factors | [Prior targets and loading floors](prior_targets.md), [prior uncertainty and conditional floor risk](prior_inference.md) |
| Robust optimization of strategic and tactical asset allocation | [Sparse multi-output factor model](sparse_factor_model.md), [sign constraints and prior-centred penalties](sign_constraints_and_priors.md), [group penalties](group_penalties_hcgl_fcgl.md), [factor covariance assembly](factor_covariance_assembly.md), [portfolio risk and CMAs case study](app_portfolio_risk_models.md) |
| Capital market assumptions with multi-asset tradable factors | [Factor covariance assembly](factor_covariance_assembly.md), [credit attribution case study](app_multi_asset_credit_attribution.md), [residual-alpha nowcasting](residual_alpha_nowcasting.md), [portfolio risk and CMAs case study](app_portfolio_risk_models.md) |
| Rolling-Ward clustering | [Causal smoothing of rolling clusters](rolling_cluster_smoothing.md), [offline cluster lineage](cluster_lineage.md) |
| Achievable Sharpe and universe selection | Planned: penalty selection and residual diagnostics |
| Sparse equity factors | Planned: empirical residual correlation |
| Model-layer attribution | Context for the factor-covariance workflow only |

## Private paper development

The sign-pooling forecasting revision, JSS and exposure-budget workspaces are retained
privately and excluded from the current Git tree. Their manuscripts, empirical figures,
inputs and replication commands are not distributed with this checkout. Public teaching
examples and the reusable FactorLasso API remain available.

FactorLasso 1.1.0 provides the single-factor and multi-factor sign rules used in
the forecasting paper. The paper's replication package remains private. Earlier public Git commits
and historical archives retain their original contents and environments. They do not
establish reproduction of the current draft.

The exposure-budget paper is cited here without publishing its workspace or inputs. Its
production-CMA illustration uses static exports prepared in OptimalPortfolios; the
factorlasso package and its public teaching examples do not depend on that exporter.

The public offline teaching scripts remain available:

```console
python examples/docs/app_multi_asset_credit_attribution.py
python examples/docs/prior_targets.py
python examples/docs/prior_inference.py
```

These examples demonstrate the methodology, not a reproduction of the local
manuscripts' numerical tables. See the [paper index](https://github.com/ArturSepp/factorlasso/blob/main/papers/README.md).

## Evidence and provenance

Keep the generated session log with any reproduced exhibit. Record the source commit, package and
solver versions, Python version, platform, command, and whether the quick or full path was used.
Never overwrite committed tables merely to make them agree with a changed environment: report the
difference and establish whether it comes from code, dependency resolution or platform-specific
solver tolerance.

Use the [interoperability page](interoperability.md) and the
[compatibility policy](https://github.com/ArturSepp/factorlasso/blob/main/COMPATIBILITY.md) for
software contracts. Use the paper-specific README, the archived DOI where applicable and the
session log for scientific reproducibility.
