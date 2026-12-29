"""Independent finite-history checks of the EW variance convention."""

import numpy as np
import pandas as pd
import pytest

import factorlasso as fl
from factorlasso.utils import _ewm


@pytest.mark.parametrize("span", [12, 52, 260])
def test_ew_covariance_at_five_dates(span):
    panel = pd.DataFrame(np.random.default_rng(42).normal(size=(100, 4)))
    expected = panel.ewm(span=span).cov()
    for i in [1, 3, 12, 51, 99]:
        got = fl.compute_ewm_covar(panel.to_numpy()[:i + 1], span=span, mean_adj_type="ewma")
        np.testing.assert_allclose(got, expected.loc[i], atol=1e-12, rtol=0)


def test_missing_rows_age_the_weights_and_keep_a_positive_gram_matrix():
    x = np.random.default_rng(23).normal(size=(36, 4))
    x[:8, 2] = np.nan
    x[12:22, 1] = np.nan
    x[20, :] = np.nan
    moments = pd.DataFrame(x).ewm(span=12)
    expected = moments.var().to_numpy()
    means = moments.mean().to_numpy()
    for stop in range(1, len(x) + 1):
        a = x[:stop]
        cov = fl.compute_ewm_covar(a, span=12, mean_adj_type="ewma")
        ready = np.isfinite(expected[stop - 1])
        np.testing.assert_allclose(np.diag(cov), expected[stop - 1], atol=1e-12, rtol=0)
        assert np.isnan(cov[~ready]).all() and np.isnan(cov[:, ~ready]).all()
        if ready.any():
            assert np.linalg.eigvalsh(cov[np.ix_(ready, ready)]).min() >= -1e-12
        # Use the direct marginal divisors and joint products of this prefix.
        w = (1 - 2 / 13) ** np.arange(stop - 1, -1, -1)
        observed = np.isfinite(a)
        mass = w @ observed
        divisor = np.full(a.shape[1], np.nan)
        divisor[ready] = mass[ready] - (w**2 @ observed[:, ready]) / mass[ready]
        centred = np.where(observed, a - means[stop - 1], 0.)
        direct = (centred.T @ (w[:, None] * centred)) / np.sqrt(np.outer(divisor, divisor))
        for policy in _ewm.NanBackfill:
            other = fl.compute_ewm_covar(a, span=12, mean_adj_type="ewma", nan_backfill=policy)
            reference = direct.copy()
            if policy == _ewm.NanBackfill.NAN_FILL:
                reference[~np.isfinite(a[-1]), :] = np.nan
                reference[:, ~np.isfinite(a[-1])] = np.nan
            np.testing.assert_allclose(other, reference, atol=1e-12, rtol=0)


def test_ew_variance_level_in_short_histories():
    draws = np.random.default_rng(77).normal(size=(2000, 52))
    for count, tolerance in [(4, .05), (13, .03), (52, .03)]:
        variances = [
            np.diag(fl.compute_ewm_covar(block[:, :count].T, span=52, mean_adj_type="ewma"))
            for block in np.split(draws, 40)
        ]
        assert abs(np.mean(variances) - 1) < tolerance


def test_ew_correlation_and_raw_mode():
    x = np.random.default_rng(43).normal(size=(25, 3))
    weights = (1 - 2 / 13) ** np.arange(len(x) - 1, -1, -1)
    moment = x.T @ (weights[:, None] * x)
    expected = moment / np.sqrt(np.outer(moment.diagonal(), moment.diagonal()))
    for options in ({}, {"mean_adj_type": "none"}):
        raw = fl.compute_ewm_covar(x, span=12, is_corr=True, **options)
        np.testing.assert_allclose(raw, expected, atol=1e-12, rtol=0)
    got = fl.compute_ewm_covar(x, span=12, is_corr=True, mean_adj_type=_ewm.MeanAdjType.EWMA)
    np.testing.assert_allclose(got, pd.DataFrame(x).ewm(span=12).corr().loc[24], atol=1e-12)


@pytest.mark.parametrize("kwargs", [
    {"b": np.ones((5, 2))}, {"covar0": np.eye(2)}, {"span": 1},
    {"span": [12, 52]}, {"ewm_lambda": 0.}, {"mean_adj_type": "insample"},
    {"mean_adj_type": "expanding"}, {"mean_adj_type": "unknown"},
])
def test_invalid_ew_covariance_requests(kwargs):
    with pytest.raises(ValueError):
        fl.compute_ewm_covar(np.ones((5, 2)), **{"mean_adj_type": "ewma", **kwargs})


def test_dated_covariance_uses_observed_log_changes_and_two_period_minimum():
    dates = pd.date_range("2017-01-31", periods=49, freq="ME")
    x = np.random.default_rng(231).normal(0, .03, (len(dates), 3))
    levels = pd.DataFrame(np.exp(x.cumsum(axis=0)), index=dates)
    spec = fl.CovarianceRequest(dates[-1], dates[-1], tuple(levels), review_frequency="ME",
                                span=12, units="annual")
    path = fl.estimate_rolling_factor_covariance(levels, spec)
    assert spec.min_periods == 2
    assert path.diagnostics[dates[1]]["status"] == "burn_in"
    expected = np.log(levels).diff().iloc[1:].ewm(span=12).cov()
    assert list(path.matrices) == list(dates[2:])
    for date, matrix in path.matrices.items():
        np.testing.assert_allclose(matrix, expected.loc[date] * 12, rtol=1e-10, atol=1e-15)
        assert matrix.attrs["variance_convention"] == "ewma_unbiased"
    raw = fl.CovarianceRequest(dates[-1], dates[-1], tuple(levels), review_frequency="ME",
                               span=12, demean=False)
    assert raw.min_periods == 1
    assert dates[1] in fl.estimate_rolling_factor_covariance(levels, raw).matrices


def test_fit_variances_use_original_observations_and_the_active_design():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(45, 3))
    y = rng.normal(size=(45, 2)) + x[:, :2]
    y[8:17, 0] = np.nan
    y[-3:, 1] = np.nan
    model = fl.LassoModel(span=12, excluded_factors={"a": ["B", "C"]}, reg_lambda=1e-5)
    fitted = model.fit(pd.DataFrame(x, columns=list("ABC")), pd.DataFrame(y, columns=["a", "b"]))
    result = fitted.estimation_result_
    np.testing.assert_allclose(result.response_var, pd.DataFrame(y).ewm(span=12).var().iloc[-1])
    for j, beta in enumerate(result.estimated_beta):
        use = np.isfinite(y[:, j])
        w = ((1 - 2 / 13) ** np.arange(len(y) - 1, -1, -1))[use]
        design = np.column_stack([np.ones(use.sum()), x[use][:, beta != 0]])
        errors = y[use, j] - x[use] @ beta
        errors -= np.average(errors, weights=w)
        h = np.trace(np.linalg.solve(design.T @ (w[:, None] * design),
                                     design.T @ (w[:, None]**2 * design)))
        expected = w @ errors**2 / (w.sum() - h)
        assert result.residual_var[j] == pytest.approx(expected, rel=1e-11)
    assert result.n_floored_responses == 0


@pytest.mark.parametrize("demean", [True, False])
def test_centred_and_legacy_residual_variances_on_ragged_history(demean):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(48, 2))
    y = 1.5 + x @ np.array([0.6, -0.8]) + rng.normal(size=len(x))
    x[[2, 41], 0] = np.nan
    y[[3, 29, 45]] = np.nan
    weights = (1 - 2 / 13) ** np.arange(len(y) - 1, -1, -1)
    use = np.isfinite(y) & np.isfinite(x).all(axis=1)
    w, design = weights[use], x[use]

    def fit(method):
        return fl.LassoModel(
            model_type=fl.LassoModelType.RIDGE, reg_lambda=0.1, span=12, demean=demean,
            residual_variance_estimator=method, edf_draws=4, edf_seed=91,
        ).fit(x, y).estimation_result_

    hat = fit("weighted_hat_trace")
    beta = hat.estimated_beta[0]
    assert np.count_nonzero(beta) == 2
    errors = y[use] - design @ beta
    if demean:
        errors -= np.average(errors, weights=w)
        design = np.column_stack((np.ones(len(w)), design))
    rss = w @ errors**2
    h = np.trace(np.linalg.solve(design.T @ (w[:, None] * design),
                                 design.T @ (w[:, None]**2 * design)))
    assert hat.residual_var[0] == pytest.approx(rss / (w.sum() - h))
    mse = fit("in_sample_mse")
    np.testing.assert_array_equal(mse.residual_var, mse.ss_res)
    edf = fit("effective_dof")
    expected_edf = rss / (w.sum() * edf.effective_residual_fraction[0])
    assert edf.residual_var[0] == pytest.approx(expected_edf)

    result = fit("centred")
    divisor = w.sum() - w @ w / w.sum() if demean else w.sum()
    assert result.residual_var[0] == pytest.approx(rss / divisor, rel=1e-12)
    assert result.n_floored_responses == 0
    for other in (hat, mse, edf):
        for field in ("estimated_beta", "ss_res", "ss_total", "r2", "response_var"):
            np.testing.assert_array_equal(getattr(result, field), getattr(other, field))


def test_redundant_support_and_one_observation_floor():
    x = np.array([[1., 1.], [2., 2.], [3., 3.], [4., 4.]])
    y = np.array([[0.], [3.], [2.], [4.]])
    model = fl.LassoModel(model_type=fl.LassoModelType.RIDGE, reg_lambda=0, warmup_period=None)
    result = model.fit(x, y).estimation_result_
    error = y.ravel() - x @ result.estimated_beta[0]
    assert result.residual_var[0] == pytest.approx(np.sum((error - error.mean())**2) / 2)
    assert result.response_var[0] == pytest.approx(y.var(ddof=1))
    boundary = model.fit(x[:3], y[:3]).estimation_result_
    assert boundary.n_floored_responses == 0
    short = model.fit(x[:2], y[:2]).estimation_result_
    assert short.n_floored_responses == 1
    assert np.isfinite(short.residual_var[0])


def test_no_intercept_with_partial_factor_history():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 2))
    y = x[:, 0] + x[:, 1] + 1
    x[2:5, 0] = np.nan
    x[10] = np.nan
    y[14] = np.nan
    model = fl.LassoModel(model_type=fl.LassoModelType.RIDGE, reg_lambda=0, span=12, demean=False)
    result = model.fit(x, y).estimation_result_
    beta = result.estimated_beta[0]
    assert np.count_nonzero(beta) == 2
    weights = (1 - 2 / 13) ** np.arange(len(x) - 1, -1, -1)
    observed = np.isfinite(y) & np.isfinite(x).any(axis=1)
    expected = np.average(y[observed]**2, weights=weights[observed])
    assert result.response_var[0] == pytest.approx(expected)
    use = observed & np.isfinite(x).all(axis=1)
    w, design = weights[use], x[use]
    h = np.trace(np.linalg.solve(design.T @ (w[:, None] * design),
                                 design.T @ (w[:, None]**2 * design)))
    expected = w @ (y[use] - design @ beta)**2 / (w.sum() - h)
    assert result.residual_var[0] == pytest.approx(expected, rel=1e-11)


def test_no_intercept_and_no_active_factors():
    x = np.arange(20.)[:, None]
    y = x + 3
    model = fl.LassoModel(model_type=fl.LassoModelType.RIDGE, reg_lambda=np.inf, demean=False)
    result = model.fit(x, y).estimation_result_
    np.testing.assert_allclose(result.response_var, np.mean(y**2, axis=0))
    np.testing.assert_allclose(result.residual_var, result.response_var)
    assert result.n_floored_responses == 0
