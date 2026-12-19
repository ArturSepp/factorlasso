"""Compare two bootstrap ranges on the same full FCGL refits of synthetic monthly returns."""
import numpy as np
import pandas as pd

from factorlasso import (
    AutoSignMethod, LassoModel, LassoModelType, LossNormalization, bootstrap_factor_betas,
)

rng = np.random.default_rng(401)
x = pd.DataFrame(rng.normal(0., .03, (72, 2)), columns=['Equity', 'Credit'])
y = pd.DataFrame(x.to_numpy() @ np.array([[.7, .4], [.2, .5]])
                 + rng.normal(0., .012, (72, 2)), columns=['Asset A', 'Asset B'])
y.loc[:11, 'Asset B'] = np.nan
model = LassoModel(
    model_type=LassoModelType.FACTOR_CLUSTER_GROUP_LASSO,
    span=36, warmup_period=12, reg_lambda=1e-5, solver='CLARABEL',
    loss_normalization=LossNormalization.WEIGHT_SUM,
    auto_sign_method=AutoSignMethod.SINGLE_FACTOR_SIGN_GUIDED,
    apply_ols_prior=True, auto_sign_constraints=True, auto_sign_adaptive_weights=True,
)
bootstrap = bootstrap_factor_betas(model, x, y, draws=30, seed=92, bandwidth=3.)
weights = pd.Series({'Asset A': .8, 'Asset B': .4})
table = bootstrap.portfolio_intervals(weights, confidence=.95)
basic = bootstrap.portfolio_intervals(weights, confidence=.95, method='basic')

# Independent aggregation in pandas, retaining same-draw cross-asset covariance.
manual = bootstrap.draws.mul(weights, level='asset', axis=0).groupby('draw').sum()
np.testing.assert_allclose(table.lower, manual.quantile(.025))
np.testing.assert_allclose(table.upper, manual.quantile(.975))
np.testing.assert_allclose(table.estimate, weights @ bootstrap.estimate)
assert bootstrap.metadata['coverage'] == 'not_validated'
assert bootstrap.response_support.observations.to_list() == [72, 60]
assert model.coef_ is None
# Reflect the joint quantiles about the original portfolio estimate.
point = weights @ model.copy().fit(x, y).coef_
np.testing.assert_allclose(table.estimate, point)
np.testing.assert_allclose(basic.lower, 2 * point - manual.quantile(.975))
np.testing.assert_allclose(basic.upper, 2 * point - manual.quantile(.025))
assert table.status.eq('coverage_not_validated').all()
comparison = pd.DataFrame({"Fitted": point, "Percentile low": table.lower,
                           "Percentile high": table.upper, "Basic low": basic.lower,
                           "Basic high": basic.upper})
print("Joint portfolio loadings from 30 refits on 72 months (60 for Asset B)")
print(comparison.to_string(float_format="{:.3f}".format))
print("Both ranges use the same draws. The basic range reflects the endpoints around the fit.")
print("These are stability ranges. Coverage has not been validated.")
