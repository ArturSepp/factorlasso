# FactorLasso package map

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

Start with [the eight models](linear_model/README.md), [the estimator](linear_model/_estimator.py)
or [the prior guide](priors/README.md). The [first fit](../../examples/docs/completed_estimator.py)
uses labelled factor and response panels.

```python
from factorlasso import LassoModel, LassoModelType
```

| Package | What it does | Example |
|---|---|---|
| [linear_model](linear_model/README.md) | Estimate loadings, inspect results, predict or nowcast | [First fit](../../examples/docs/completed_estimator.py) |
| [priors](priors/README.md) | Turn evidence into targets, bounds, weights and signs for a fit | [Four prior decisions](../../examples/prior_decisions.py) |
| [cluster](cluster/README.md) | Discover response groups and stabilise them over time | [Rolling groups](../../examples/docs/rolling_cluster_smoothing.py) |
| [model_selection](model_selection/README.md) | Choose a penalty using held-out responses | [Compare selectors](../../examples/docs/penalty_selection.py) |
| [diagnostics](diagnostics/README.md) | Inspect sparsity, residual dependence and cluster history | [Missing factors](../../examples/docs/residual_diagnostics.py) |
| [covariance](covariance/README.md) | Combine loadings, factor moments and residual risk | [Assemble covariance](../../examples/docs/factor_covariance_assembly.py) |
| [inference](inference/README.md) | Quantify uncertainty in means, regressions and sign evidence | [Weighted inference](../../examples/docs/weighted_inference.py) |
| [utils](utils/README.md) | Align panels, weight observations and encode groups | [Ragged histories](../../examples/docs/ewma_weighting_and_ragged_histories.py) |

Use [root exports](__init__.py) or their public subpackages. Links into private files
show where to read the implementation. The [software design](../../docs/software_design.md)
explains how the packages interact. The [example catalogue](../../docs/task-guides.md)
links the runnable scripts.
