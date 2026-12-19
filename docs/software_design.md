---
myst:
  html_meta:
    description: >-
      Software design of factorlasso: the module layers from EWMA kernels to covariance
      containers, the data flow of a fit and of a rolling estimation, the scikit-learn boundary
      and the dependency surface.
---

# Software design

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-09-26](https://github.com/ArturSepp/factorlasso/commit/26290d6bb9f527a0276eb4caa231211ce07819a9)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

factorlasso is one estimator surrounded by the pieces it needs: numerical kernels below it, the
derivation of clusters, signs and priors beside it, selection and diagnostics around it, and
covariance containers after it. This page maps the modules to those roles, follows the data
through a fit, and states where the package ends.

The [completed-estimator contract](completed_estimator.md) defines that endpoint:
a fitted `LassoModel` with usable labelled coefficients, intercepts and diagnostics,
plus caller-maintained units and date metadata. Its offline example reaches and
inspects this object before any downstream application.

## Module layers

Start with [model and estimation choices](index.md#model-and-estimation) or
[signs and priors](index.md#signs-and-priors). The [example catalogue](task-guides.md#scripts-by-article)
pairs each method with a runnable script.

For a guide to the source files, see the [package map](../src/factorlasso/README.md),
[linear model guide](../src/factorlasso/linear_model/README.md) and
[prior guide](../src/factorlasso/priors/README.md). The site offers these three
Markdown files as downloads. Open them in the checkout to follow their relative
links to the implementation.

| Subpackage | Responsibility |
|---|---|
| `utils` | Panel alignment, masks, observation weights and group indicators |
| `inference` | Weighted regressions and means, joint covariance, sign evidence and interval calibration |
| `cluster` | Dependence, hierarchical partitions, causal smoothing and stability |
| `priors` | Sign restrictions, penalty weights, OLS targets, expert bounds and prior inference |
| `linear_model` | Fit, prediction, nowcasting, paths, bootstrap and test inversion |
| `covariance` | Dated moments, factor and residual covariance, scenarios and alpha uncertainty |
| `diagnostics` | Residual tests, effective sparsity and retrospective cluster lineage |
| `model_selection` | Expanding-window selection by predictive fit or residual diagonality |

Every public name is exported from the package root and from the one subpackage that owns it;
the [API reference](api.rst) groups them by the article that documents them. Modules with a
leading underscore are internal. Version 1.0 removes the earlier flat modules such as
`factorlasso.lasso_estimator` and `factorlasso.cluster_utils`. Use the root or public
subpackage imports listed in the
[migration and compatibility policy](https://github.com/ArturSepp/factorlasso/blob/main/COMPATIBILITY.md).

The import graph runs one way. `utils` imports no other subpackage; `cluster` and
`inference` import `utils`; `priors` imports `utils` and `inference`; `covariance` may
import `utils`, `cluster` and `inference`; `linear_model` imports `utils`,
`cluster` and `priors`; `diagnostics` imports `utils` and `covariance`, because the lineage reads
covariance snapshots; and `model_selection` imports `utils`, `linear_model` and `diagnostics`.
The rolling clustering refers to `LassoModel` only for type checking, which keeps the graph
acyclic. A test of the package enforces these edges.

```mermaid
flowchart TB
    utils["utils: EWMA, group loadings, panel preparation"]
    cluster["cluster: dependence, partitions, smoothing, stability"]
    priors["priors: signs, prior centres, bounds, inference"]
    linear["linear_model: LassoModel and the solvers"]
    covariance["covariance: snapshots and assembly"]
    diagnostics["diagnostics: residual tests, offline lineage"]
    selection["model_selection: LassoModelCV, LassoModelDiagonalityCV"]
    utils --> cluster
    inference["inference: weighted statistics and Gaussian calibration"]
    utils --> inference
    inference --> priors
    utils --> priors
    cluster --> linear
    priors --> linear
    inference --> covariance
    cluster --> covariance
    covariance --> diagnostics
    linear --> selection
    diagnostics --> selection
```

The shared utilities support clustering and inference. Prior applications use inference
while retaining floor and sign policy; alpha reporting retains its recursive weights
and reuses the existing calendar kernel. Existing prior-facing types keep their
module paths and delegate numerical work to the inference capability.

## A fit, step by step

`LassoModel.fit(x, y)` runs the same sequence for every mode; each step is skipped when the mode
or the settings do not need it.

1. **Prepare the panels.** Align dates, record the valid mask of every response, de-mean with
   uniform or EWMA weights, and zero-fill the masked cells for the solver
   ([EWMA weighting](ewma_weighting_and_ragged_histories.md)).
2. **Discover or accept clusters.** Build the dependence matrix of the responses, optionally
   remove the dominant mode, and cut the Ward tree; or take `group_data` or `external_clusters`
   ([cluster discovery](cluster_discovery.md)).
3. **Derive signs, centres and weights.** Use single-factor or joint evidence to gate signs,
   compute OLS prior centres, resolve explicit signs and priors, and compute
   adaptive weights ([conventions](conventions.md)).
4. **Solve.** Build the CVXPY programme of the mode and solve it with the configured solver and
   fallbacks ([sparse factor model](sparse_factor_model.md)).
5. **Record.** Store the loadings, the intercepts, the fit diagnostics, the clusters and the
   residual panel for nowcasts. Inspect `derived_signs_` for hard restrictions and
   `penalty_centre_` for the final target after any recentring on a bound.

The fit restores every fitted attribute to its previous value if an exception escapes. This
includes diagnostics written during preparation. A non-raising solve with no solution still
warns and publishes its result. The [conventions](conventions.md) distinguish those cases
and explain labelled versus positional input alignment.

The penalty-independent part of steps 1 to 3 is shared across a grid by
`LassoModel.fit_reg_lambda_path`, which the selectors use for the group-LASSO family
([penalty selection](penalty_selection.md)). It returns independent fitted models and restores
the template's fitted state on both success and error.

## A rolling estimation

Each loading fit uses one estimation window. The caller schedules those fits, while
`estimate_rolling_factor_covariance` computes [dated factor moments](factor_covariance_assembly.md)
from levels using the request’s availability cutoff and review dates. A rolling
consumer computes causal partitions with `compute_rolling_smoothed_clusters`, fits a `LassoModel`
per date with `external_clusters`, and stores each date's loadings, factor covariance and residual
variances in a `CurrentFactorCovarData`, collected in a `RollingFactorCovarData`.
[factormodels](https://github.com/ArturSepp/tradablefactors) orchestrates the financial application.
OptimalPortfolios consumes supplied alphas and covariance for optimisation.
Stability statistics and pooled scoring read the partitions; the offline lineage reads the
rolling container and is the only component that looks at the whole panel at once
([offline cluster lineage](cluster_lineage.md)).

## The scikit-learn boundary

`LassoModel` follows the scikit-learn estimator protocol, `fit`, `predict`, `score`, `get_params`
and `set_params`, without inheriting from a scikit-learn class and without importing scikit-learn
at module level; a guarded hook imports it only when an installed scikit-learn asks for estimator
tags. The package's own selectors split time series by expanding windows, which generic shuffled
cross-validation does not ([scikit-learn interoperability](interoperability.md)).

## Dependency surface

The runtime dependencies are NumPy, pandas, SciPy, CVXPY and openpyxl. The default solver,
CLARABEL, is installed with CVXPY; other CVXPY solvers can be named in `solver` and
`solver_fallbacks`. factorlasso is a leaf of the author's package stack: it imports none of the
other packages, while factormodels depends on its estimation API. The linter bans
imports of the other stack packages outright and bans a module-level scikit-learn import.

## See also

- [Conventions and glossary](conventions.md): the notation, the loss and the precedence rules.
- [API reference](api.rst): every public name and the `LassoModel` parameter map.
- [Examples and recipes](task-guides.md): every runnable script.
- [Choosing a sparse-regression workflow](comparison.md).
