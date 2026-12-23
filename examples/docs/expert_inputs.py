"""Offline demonstration of named-set conditioning and peer loading budgets."""
from __future__ import annotations

from enum import Enum
import numpy as np
import pandas as pd

from factorlasso import (
    BudgetRule, LassoModel, LassoModelType, LossNormalization, PriorBoundCentre, PriorBoundScope,
)


def run(*, display: bool = False) -> LassoModel:
    """Check leave-one-out budgets against explicit peer averaging."""
    rng = np.random.default_rng(716)
    raw = rng.normal(size=(180, 3))
    raw -= raw.mean(axis=0)
    orthogonal = np.linalg.qr(raw)[0] * np.sqrt(len(raw))
    x = pd.DataFrame(orthogonal, columns=['a', 'b', 'c'])
    x['b'] = .35 * x.a + np.sqrt(1 - .35**2) * x.b
    y = pd.DataFrame({f'fund{i}': (1 + i * .1) * x.a + .4 * x.b for i in range(5)})
    model = LassoModel(
        model_type=LassoModelType.GROUP_LASSO,
        group_data=pd.Series('cluster', index=y.columns),
        apply_ols_prior=True,
        factor_for_prior={name: 'a' for name in y.columns},
        expert_prior_budget_rule=BudgetRule.CLUSTER_MEAN,
        expert_prior_bound_centre=PriorBoundCentre.FLOOR,
        expert_prior_bound_scope=PriorBoundScope.ALL,
        reg_lambda=0., loss_normalization=LossNormalization.WEIGHT_SUM,
    ).fit(x=x, y=y)
    for fund in y:
        peers = model.budget_first_pass_coef_.drop(index=fund).abs().mean()
        np.testing.assert_allclose(model.resolved_budgets_.loc[fund], peers, atol=1e-12)
    np.testing.assert_allclose(model.resolved_budgets_.b, .4, atol=1e-6)
    np.testing.assert_allclose(model.prior_bound_diagnostics_.slack, .35 * .4, atol=1e-6)
    # At zero penalty the exact least-squares solution lies on the floor.
    # Compare both fits to that solution at the precision shown below.
    original = model.copy({'expert_prior_bound_centre': PriorBoundCentre.PRIOR}).fit(x, y)
    np.testing.assert_allclose(original.penalty_centre_.at['fund0', 'a'], 1.14, atol=1e-6)
    np.testing.assert_allclose(model.penalty_centre_.at['fund0', 'a'], 1., atol=1e-6)
    least_squares = np.linalg.lstsq(x, y, rcond=None)[0].T
    np.testing.assert_allclose(model.prior_lower_bounds_.a, least_squares[:, 0], atol=1e-6)
    for fit in (original, model):
        np.testing.assert_allclose(fit.coef_, least_squares, atol=1e-4, rtol=0)
    if display:
        print("How the peer budget moves the target for factor a")
        print(pd.DataFrame({"PRIOR centre": original.penalty_centre_.a,
                            "FLOOR centre": model.penalty_centre_.a,
                            "Fitted under either rule": model.coef_.a}).round(3).to_string())
        print("The peer budget reduces the target by 0.35 × 0.40 = 0.14.")
        print("At zero penalty only the lower bound restricts the loading.")

    # A zero loading is estimated as a constraint; the remaining loading refits.
    restricted = LassoModel(
        excluded_factors={'fund0': ('b', 'c')},
        reg_lambda=0., span=None, demean=False,
    ).fit(x=x, y=y[['fund0']])
    assert restricted.coef_.loc['fund0', ['b', 'c']].eq(0).all()
    expected = np.linalg.lstsq(x[['a']], y.fund0, rcond=None)[0]
    np.testing.assert_allclose(restricted.coef_.loc['fund0', ['a']], expected, atol=1e-6)
    return model


class Locals(Enum):
    EXPERT_INPUTS = 1


def run_local(local: Locals):
    if local is not Locals.EXPERT_INPUTS:
        raise ValueError(f'Unknown local case: {local}')
    return run(display=True)


if __name__ == '__main__':
    run_local(local=Locals.EXPERT_INPUTS)
