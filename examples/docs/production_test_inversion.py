"""Can zero equity exposure explain the same synthetic portfolio as the fitted loading?"""
import numpy as np
import pandas as pd

from factorlasso import FactorTestInversion, LassoModel, LassoModelType


rng = np.random.default_rng(42)
x = pd.DataFrame(rng.normal(0., .04, (48, 2)), columns=['Equity', 'Credit'])
y = pd.DataFrame(x.to_numpy() @ np.array([[.6, .2], [.3, .8]])
                 + rng.normal(0., .01, (48, 2)), columns=['A', 'B'])
y.loc[:7, 'B'] = np.nan
model = LassoModel(model_type=LassoModelType.FACTOR_CLUSTER_GROUP_LASSO,
    reg_lambda=1e-5, span=36, warmup_period=8, solver='CLARABEL')
baseline = model.copy().fit(x, y).coef_.copy()
contrast = pd.DataFrame(0., index=y.columns, columns=x.columns)
contrast['Equity'] = [.7, .3]

# This synthetic example has independently known iid Gaussian covariance shape.
# The unknown common variance is eliminated by conditioning.
engine = FactorTestInversion(model, x, y,
    covariance=np.eye(int(y.notna().sum().sum())), draws=39, seed=7)
point = float(baseline.Equity @ np.array([.7, .3]))
test = engine.test(contrast, point)
assert test['pvalue'] == 1.
pd.testing.assert_frame_equal(engine.estimate, baseline)
assert model.coef_ is None

# The score at the production point is zero under the independently calculated
# absolute-deviation statistic, so every simulated score is at least as extreme.
assert abs(point-float((baseline*contrast).to_numpy().sum())) < 1e-12
assert test['estimate'] == point

# Test a second candidate. Setting this value to zero asks whether the
# portfolio has any underlying Equity exposure at all.
candidate = 0.
other = engine.test(contrast, candidate)


def independent_rank(value):
    """Project onto the five nuisance columns directly for this identity-covariance case."""
    dates, assets = np.where(y.notna())
    equity = x.Equity.to_numpy()[dates]
    credit = x.Credit.to_numpy()[dates]
    a, b = assets == 0, assets == 1
    # Equity loadings (value + .3*d, value - .7*d) have the required weighted sum.
    nuisance = np.column_stack([a, b, credit * a, credit * b, equity * (.3 * a - .7 * b)])
    q, _ = np.linalg.qr(nuisance)
    observed = y.to_numpy()[dates, assets]
    offset = equity * value
    centre = offset + q @ (q.T @ (observed - offset))
    radius = np.linalg.norm(observed - centre)
    random = np.random.default_rng(7).normal(size=(39, len(observed)))
    directions = random - (random @ q) @ q.T
    distances = []
    for direction in directions:
        sample = np.full(y.shape, np.nan)
        sample[dates, assets] = centre + radius * direction / np.linalg.norm(direction)
        response = pd.DataFrame(sample, index=y.index, columns=y.columns)
        slopes = model.copy().fit(x, response).coef_.Equity
        distances.append(abs(.7 * slopes.A + .3 * slopes.B - value))
    return np.count_nonzero(np.asarray(distances) >= abs(point - value))


exceedances = independent_rank(candidate)
assert other['pvalue_exact'] and other['draws_completed'] == 39
np.testing.assert_allclose(other['pvalue'], (1 + exceedances) / 40)
assert test['draws_completed'] == 0
print("Portfolio Equity loading under a fixed identity covariance shape")
print(f"{'Candidate':>10} {'Distance':>10} {'Refits':>8} {'p-value':>10}")
for result in (test, other):
    print(f"{result['candidate']:10.3f} {abs(point - result['candidate']):10.3f}"
          f" {result['draws_completed']:8d} {result['pvalue']:10.3f}")
print(f"At the fitted point the distance is zero. For the second candidate, "
      f"{exceedances} of 39 refits were at least as far away.")

# With estimated covariance, independently validated calibration is compulsory.
estimated = FactorTestInversion(model, x, y, draws=39, seed=7)
try:
    estimated.intervals({'portfolio Equity': contrast})
except ValueError as error:
    assert 'passing independent calibration' in str(error)
    print("Estimating the covariance shape requires a separate calibration before inversion.")
else:
    raise AssertionError('Estimated noise must not acquire an exact-coverage label')
