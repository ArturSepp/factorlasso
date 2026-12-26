# Discover and stabilise response groups

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

Which responses should share a penalty? Build a dependence matrix on the training
history, convert it to distances and cut a hierarchical tree. The [grouped
estimators](../linear_model/README.md) use the resulting partition to define blocks.

```python
from factorlasso.cluster import DependenceMeasure, DistanceTransform, ClusterSmootherType
```

Run the [rolling example](../../../examples/docs/rolling_cluster_smoothing.py).
Compare how often the groups change under different smoothing rules. Check that a
decision at one date uses only information available by then. The [lineage
report](../diagnostics/README.md) answers a separate retrospective question.

`linkage_method` accepts the SciPy names `single`, `complete`, `average`,
`weighted`, `centroid`, `median` and `ward`. A change of distance scale can
change the tree. Keep both choices fixed when comparing smoothing rules.

## Implementation

| Source | Responsibility |
|---|---|
| [_dependence](_dependence.py) | Estimate dependence, including Gerber measures |
| [_hierarchical](_hierarchical.py) | Transform correlations, build the tree and recover partitions by frequency |
| [_response](_response.py) | Prepare dependence from the fitted response panel and cut the linkage |
| [_smoothing](_smoothing.py) | Update similarities or distances using earlier operating partitions |
| [_calibration](_calibration.py) | Set the partition bonus at the sampling noise of the correlation estimate |
| [_stability](_stability.py) | Measure co-membership and stability on rolling histories |
| [_standardization](_standardization.py) | Use stability to pool within-group variances for scoring |

[Discovery](../../../docs/cluster_discovery.md) ·
[Rolling smoothing](../../../docs/rolling_cluster_smoothing.md) ·
[Stability and scoring](../../../docs/cluster_stability_and_pooled_scoring.md) ·
[Package map](../README.md)
