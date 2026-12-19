# Assemble risk from a factor model

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

Combine [fitted response loadings](../linear_model/README.md), factor covariance
and residual risk. Keep the response order, time horizon and annualisation
consistent across all three inputs.

```python
from factorlasso.covariance import CurrentFactorCovarData, CovarianceRequest, ResidualType
```

Run [the assembly example](../../../examples/docs/factor_covariance_assembly.py).
Compare the result with the known covariance of the synthetic panel. Check what
happens as the sample grows and when you change the residual model.

- For a dated estimate, use `CovarianceRequest` and check which observations
  were available before using the resulting matrices.
- For residual dependence, [compare correlations](../../../examples/docs/empirical_residual_correlation.py)
  with the diagonal case and check observed pair counts.
- For uncertainty in residual means, [inspect alpha uncertainty](../../../examples/docs/alpha_uncertainty.py)
  separately from the covariance of returns.

## Implementation

| Source | Responsibility |
|---|---|
| [_factor_covar](_factor_covar.py) | Assemble current and rolling estimates, factor contributions and residual risk |
| [_dated](_dated.py) | Validate dated requests and deliver factor moments or sample covariance |
| [_scenarios](_scenarios.py) | Build labelled risk scenarios for requested dates |
| [_residual_correlation](_residual_correlation.py) | Estimate residual dependence from overlapping observations |
| [_alpha_uncertainty](_alpha_uncertainty.py) | Quantify uncertainty of recursive exponentially weighted residual means |

[Assembly](../../../docs/factor_covariance_assembly.md) ·
[Residual dependence](../../../docs/empirical_residual_correlation.md) ·
[Alpha uncertainty](../../../docs/alpha_uncertainty.md) ·
[Package map](../README.md)
