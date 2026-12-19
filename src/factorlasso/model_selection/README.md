# Choose a regularisation penalty

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

Choose a [model specification](../linear_model/README.md) and a grid of penalties.
Both selectors fit expanding training windows and examine subsequent observations.
The criterion determines which penalty wins.

```python
from factorlasso.model_selection import LassoModelCV, LassoModelDiagonalityCV
```

Run [the comparison](../../../examples/docs/penalty_selection.py) twice, with
and without the omitted driver. Inspect `best_lambda_` on each selector.

- For prediction, compare the mean held-out R² across folds in `cv_scores_`.
- For a diagonal residual model, inspect `diagnostics_` and `passed_`. The
  largest penalty that passes the sphericity threshold wins. If every penalty
  fails, the minimum-statistic fallback still returns a penalty. Check
  `missing_factors_` and [examine residuals](../diagnostics/README.md)
  before using a diagonal residual covariance.

Use `refit=False` to study selection alone. For a final fit, keep the
evaluation period separate from the data supplied to the selector.

## Implementation

| Source | Responsibility |
|---|---|
| [_cv](_cv.py) | Construct time-ordered folds, score held-out predictions and optionally refit |
| [_diagonality](_diagonality.py) | Assess residual sphericity by fold, select a passing penalty and diagnose failure |

[Penalty selection](../../../docs/penalty_selection.md) ·
[Residual diagnostics](../../../docs/residual_diagnostics.md) ·
[Package map](../README.md)
