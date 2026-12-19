# Inspect residuals and interpret cluster history

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [factorlasso](https://github.com/ArturSepp/factorlasso).
Software citation: [CITATION.cff](https://github.com/ArturSepp/factorlasso/blob/main/CITATION.cff).

A high held-out R² can coexist with a missing common driver. Use the residual
spectrum to check the factor set, then inspect the loadings and the history of
response groups to see where the remaining structure comes from.

```python
from factorlasso.diagnostics import diagnose_residuals, effective_sparsity, analyze_cluster_lineage
```

## Two questions to try

- [What if a factor is missing?](../../../examples/docs/residual_diagnostics.py)
  Compare a complete model with the same panel after omitting a driver. Check the
  leading residual component against the reference edge. The [diagonality
  selector](../model_selection/README.md) also reports evidence of missing factors.
- [Which groups persisted?](../../../examples/docs/cluster_lineage.py)
  Follow changes in membership across rolling partitions. Persistent report labels
  help interpret splits and mergers. For decisions at a given date use the
  [causal clustering tools](../cluster/README.md).

Check residual dependence before choosing a residual model for
[covariance assembly](../covariance/README.md).

## Implementation

| Source | Responsibility |
|---|---|
| [_residuals](_residuals.py) | Measure sparsity, residual correlation, off-diagonal mass and missing components |
| [_lineage](_lineage.py) | Match groups through time, apply a taxonomy and generate a report |

[Residual diagnostics](../../../docs/residual_diagnostics.md) ·
[Cluster lineage](../../../docs/cluster_lineage.md) ·
[Package map](../README.md)
