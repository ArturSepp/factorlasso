# Prepare labelled panels and weights

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

A factor panel and a response panel must describe the same dates. These helpers
align inputs for [estimation](../linear_model/README.md), represent response
groups and compute exponentially weighted moments.

```python
from factorlasso.utils import get_x_y_np, compute_ewm, set_group_loadings
```

Run [the ragged-history example](../../../examples/docs/ewma_weighting_and_ragged_histories.py).
Keep a missing observation in its calendar position. Compare the available
weight mass of two responses before interpreting the same penalty on each.

## Where the results go

- The solvers use prepared arrays and validity masks. Grouped penalties also
  need membership information aligned with the response columns.
- [Inference](../inference/README.md) and [prior analytics](../priors/README.md)
  share the calendar and input checks. `UnidentifiedPolicy.RAISE` stops a joint
  sign fit on insufficient evidence. `UnidentifiedPolicy.RELEASE` leaves those
  automatic restrictions open and records a warning.

## Implementation

| Source | Responsibility |
|---|---|
| [_panel](_panel.py) | Align observations, track validity and demean solver inputs |
| [_ewm](_ewm.py) | Compute decay, moving moments and group-loading matrices |
| [_hac](_hac.py) | Construct Bartlett lag weights on a calendar grid |
| [_pooled_inputs](_pooled_inputs.py) | Validate labelled pooling inputs and define the unidentified-slope policy |
| [_covariance_export](_covariance_export.py) | Check labels and attach provenance to exported covariance matrices |

[Weighting and ragged histories](../../../docs/ewma_weighting_and_ragged_histories.md) ·
[Sign decisions](../../../docs/gated_cluster_pooled_signs.md) ·
[Package map](../README.md)
