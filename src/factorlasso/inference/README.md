# Quantify uncertainty and evaluate sign evidence

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

Start with the quantity being estimated and the observation calendar. Weighted
means and regressions feed intervals and joint covariance calculations. Pooled
slopes supply evidence to the [automatic sign rules](../priors/README.md).

```python
from factorlasso.inference import compute_wls_hac_statistics, estimate_influence_covariance
```

Run [weighted inference](../../../examples/docs/weighted_inference.py) to follow
a regression from observations to uncertainty. Preserve gaps on the original
time grid for lagged score products. For asynchronous response histories, see
the [pooled sign example](../../../examples/docs/gated_cluster_pooled_signs.py).

[Hierarchical pooling](../../../examples/docs/hierarchical_pooling.py) shrinks
noisy means. For uncertainty that requires refitting a penalised model, see the
[bootstrap and inversion implementations](../linear_model/README.md).

## Implementation

| Source | Responsibility |
|---|---|
| [_wls](_wls.py) | Fit weighted least squares on incomplete histories |
| [_geometry](_geometry.py) | Build linear estimates and Bartlett lag forms |
| [_mean](_mean.py) | Track fixed weighted-mean geometry and expected variance estimates |
| [_sandwich](_sandwich.py) | Aggregate score products on the original calendar |
| [_joint_hac](_joint_hac.py) | Combine influences and propagate covariance to prespecified targets |
| [_joint_regression](_joint_regression.py) | Construct joint coefficient and scale regions |
| [_ar1](_ar1.py) | Calibrate stationary first-order autoregressive intervals |
| [_gaussian](_gaussian.py) | Calibrate linear and quadratic Gaussian pivots |
| [_intervals](_intervals.py) | Build intervals for linear targets |
| [_quadratic](_quadratic.py) | Compute quadratic quantiles and norm bounds |
| [_scalar_capacity](_scalar_capacity.py) | Bound quadratic and positive-part functionals |
| [_covariance_moments](_covariance_moments.py) | Match covariance moments while preserving positive semidefiniteness |
| [_resampling](_resampling.py) | Resample residuals jointly for fixed weighted means |
| [_pooling](_pooling.py) | Pool means with correlated measurement error |
| [_pooled_signs](_pooled_signs.py) | Screen signs on complete grouped panels |
| [_ragged_signs](_ragged_signs.py) | Estimate conditional signs from observed cells with date-level scores |
| [_conditional_signs](_conditional_signs.py) | Evaluate Gaussian reference geometry and directional risk |
| [_validation](_validation.py) | Validate linear estimates, covariance matrices and shapes |

[Weighted inference](../../../docs/weighted_inference.md) ·
[Sign evidence](../../../docs/gated_cluster_pooled_signs.md) ·
[Hierarchical pooling](../../../docs/hierarchical_pooling.md) ·
[Package map](../README.md)
