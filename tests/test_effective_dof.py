"""Date-local residual calibration, separate from the regression objective."""

import numpy as np
import pandas as pd
import pytest

from factorlasso import LassoModel, ResidualVarianceEstimator


def _panel():
    rng = np.random.default_rng(744)
    x = pd.DataFrame(rng.normal(size=(48, 3)), columns=list("abc"))
    y = pd.DataFrame(rng.normal(size=(48, 2)), columns=list("AB"))
    y["A"] += x["a"] + 2.0
    return x, y


def test_methods_share_the_same_fit_and_raw_diagnostics():
    x, y = _panel()
    base = LassoModel(span=12, reg_lambda=0.1).fit(x, y)
    assert base.residual_variance_estimator == "weighted_hat_trace"
    assert base.estimation_result_.effective_residual_fraction is None
    for method in ResidualVarianceEstimator:
        model = base.copy(kwargs=dict(residual_variance_estimator=method, edf_draws=4))
        result = model.fit(x, y).estimation_result_
        for field in ("ss_res", "ss_total", "r2", "estimated_beta", "response_var"):
            np.testing.assert_array_equal(
                getattr(result, field), getattr(base.estimation_result_, field)
            )
        if method == "in_sample_mse":
            np.testing.assert_array_equal(result.residual_var, result.ss_res)
        elif method == "weighted_hat_trace":
            np.testing.assert_array_equal(result.residual_var, base.estimation_result_.residual_var)
        else:
            assert np.isfinite(result.residual_var).all()
            assert not np.array_equal(result.residual_var, base.estimation_result_.residual_var)


def test_full_rank_weighted_hat_trace_is_independent_of_svd_roundoff(monkeypatch):
    """Vary the decomposition order while keeping observations, weights and fit fixed."""
    from factorlasso.linear_model._state import _fit_variances

    x, y = _panel()
    beta = LassoModel(span=12, reg_lambda=0.1).fit(x, y).estimation_result_.estimated_beta
    args = x.to_numpy(), y.to_numpy(), beta, 12, True, np.zeros(2, dtype=bool)
    expected, response, floored = _fit_variances(*args)
    assert np.isfinite(expected).all()
    svd = np.linalg.svd

    # P A = U S V' implies A = (P' U) S V'. Undo the permutation of the left
    # vectors so only the factorisation's floating-point evaluation order changes.
    def shifted_svd(a, *args, **kwargs):
        u, s, vt = svd(np.roll(a, shift, axis=0), *args, **kwargs)
        return np.roll(u, -shift, axis=0), s, vt

    monkeypatch.setattr(np.linalg, "svd", shifted_svd)
    for shift in range(1, 9):
        actual, other_response, other_floored = _fit_variances(*args)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(other_response, response)
        assert other_floored == floored == 0


@pytest.mark.parametrize("rows", [36, 41])
def test_weighted_hat_trace_single_column_and_ragged_design(rows):
    """Use the finite histories of the two incomplete-panel regression cases."""
    from factorlasso.linear_model._state import _weighted_hat_trace

    x = _panel()[0].to_numpy()[:rows, :2]
    w = (1 - 2 / 13) ** np.arange(rows - 1, -1, -1)
    intercept = np.ones((rows, 1))
    np.testing.assert_allclose(_weighted_hat_trace(intercept, w), w @ w / w.sum(), rtol=1e-13)
    design = np.column_stack((intercept, x))
    gram = design.T @ (w[:, None] * design)
    expected = np.trace(np.linalg.solve(gram, design.T @ (w[:, None]**2 * design)))
    trace = _weighted_hat_trace(design, w)
    np.testing.assert_allclose(trace, expected, rtol=1e-13, atol=0)
    assert _weighted_hat_trace(np.asfortranarray(design), w) == trace


@pytest.mark.parametrize("rows", [3, 48])
def test_weighted_hat_trace_with_redundant_columns_matches_projector(rows):
    from factorlasso.linear_model._state import _weighted_hat_trace

    x = _panel()[0].to_numpy()[:rows]
    design = np.column_stack((np.ones(rows), x, x[:, 0]))
    w = (1 - 2 / 13) ** np.arange(rows - 1, -1, -1)
    weighted = np.sqrt(w[:, None]) * design
    projector = weighted @ np.linalg.pinv(weighted, rcond=max(weighted.shape) * np.finfo(float).eps)
    expected = np.trace(w[:, None] * projector)
    np.testing.assert_allclose(_weighted_hat_trace(design, w), expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    "kwargs",
    [{"edf_draws": 1}, {"edf_draws": 2.5}, {"edf_seed": -1},
     {"edf_seed": True}, {"residual_variance_estimator": "oracle"}],
)
def test_invalid_configuration_rejected_at_construction_and_fit(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        LassoModel(**kwargs)
    x, y = _panel()
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        LassoModel().set_params(**kwargs).fit(x, y)


def _edf(**options):
    from factorlasso import LassoModelType

    kwargs = dict(
        model_type=LassoModelType.RIDGE, reg_lambda=0.25,
        residual_variance_estimator="effective_dof", edf_seed=91, edf_draws=6,
    )
    kwargs.update(options)
    return LassoModel(**kwargs)


def test_weighted_ridge_matches_direct_covariance_and_fit_variance():
    """Independently form H, then 1 - 2 C + V with finite-draw covariances."""
    x, y = _panel()
    y = y[["A"]]
    model = _edf(demean=False, loss_normalization="weight_sum").fit(x, y, span=15)
    design = x.to_numpy()
    w = (7 / 8) ** np.arange(len(x) - 1, -1, -1)
    w /= w.sum()
    gram = design.T @ (w[:, None] * design)
    hat = design @ np.linalg.solve(gram + 0.25 * np.eye(3), design.T * w)
    errors = y.A.to_numpy() - hat @ y.A.to_numpy()
    rng = np.random.default_rng(91)
    # For one response the pilot scale cancels from the ratio.
    z = rng.normal(size=(6, len(x)))
    z -= z.mean(axis=0)
    pred = z @ hat.T
    noise = np.sum(w * z**2)
    c = np.sum(w * pred * z) / noise
    v = np.sum(w * pred**2) / noise
    expected = (w @ errors**2) / (1 - 2 * c + v)
    np.testing.assert_allclose(model.estimation_result_.residual_var, [expected], rtol=1e-8)
    np.testing.assert_allclose(
        model.estimation_result_.effective_residual_fraction, [1 - 2 * c + v], rtol=1e-8
    )


def test_intercept_ragged_ew_history_matches_direct_demeaning():
    x, y = _panel()
    x.iloc[1, 0] = np.nan
    y.iloc[[0, 5, 17], 0] = np.nan
    y.iloc[:42, 1] = np.nan
    model = _edf(reg_lambda=np.inf, span=9)
    with pytest.warns(UserWarning, match="warmup_period") as messages:
        model.fit(x, y)
    assert len(messages) == 1
    assert np.isnan(model.estimation_result_.residual_var[1])
    use = (x.notna().all(axis=1) & y.A.notna()).values
    w = use * 0.8 ** np.arange(len(x) - 1, -1, -1)
    w /= w.sum()
    obs = y.A.fillna(0).to_numpy()
    raw = w @ (obs - w @ obs)**2
    # The first column of an upper triangular covariance root has a single entry.
    z = np.random.default_rng(91).normal(size=(6, len(x), 2))[:, :, 0]
    e = z - (z @ w)[:, None]
    divisor = (np.var(e, axis=0) @ w) / (np.var(z, axis=0) @ w)
    np.testing.assert_allclose(model.estimation_result_.residual_var[0], raw / divisor)


def test_date_prefix_reproducibility_and_no_global_rng_usage():
    x, y = _panel()
    m = _edf()
    state = np.random.get_state()
    m.fit(x.iloc[:35], y.iloc[:35], span=12)
    first = m.estimation_result_.residual_var.copy()
    np.testing.assert_array_equal(state[1], np.random.get_state()[1])
    x.iloc[35:] *= 100
    y.iloc[35:] -= 50
    m.fit(x, y, span=12)
    m.fit(x.iloc[:35], y.iloc[:35], span=12)
    np.testing.assert_array_equal(m.estimation_result_.residual_var, first)
    other = m.copy(kwargs={"edf_seed": 13}).fit(x.iloc[:35], y.iloc[:35], span=12)
    assert not np.array_equal(other.estimation_result_.residual_var, first)


def test_zero_noise_and_no_fit_have_no_artificial_floor():
    x, y = _panel()
    model = _edf(reg_lambda=np.inf)
    result = model.fit(x, y * 0).estimation_result_
    assert np.isnan(result.residual_var).all()
    assert result.n_floored_responses == 0
    model.set_params(warmup_period=60)
    with pytest.warns(UserWarning, match="warmup_period"):
        result = model.fit(x, y).estimation_result_
    assert np.isnan(result.residual_var).all()


def test_refit_failure_restores_previous_fit(monkeypatch):
    x, y = _panel()
    m = _edf().fit(x, y)
    original = m.estimation_result_
    original_fit = LassoModel.fit

    def fail_on_refit(self, *args, **kwargs):
        if self is not m:
            raise RuntimeError("bootstrap failed")
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(LassoModel, "fit", fail_on_refit)
    with pytest.raises(RuntimeError, match="bootstrap failed"):
        m.fit(x, 2 * y)
    assert m.estimation_result_ is original


def test_path_uses_each_penalty():
    x, y = _panel()
    m = _edf(edf_draws=3)
    path = m.fit_reg_lambda_path(x, y, [0.2, 0.8], span=7)
    for sub in path:
        single = sub.copy().fit(x, y, span=7)
        np.testing.assert_allclose(
            sub.estimation_result_.residual_var, single.estimation_result_.residual_var
        )


def test_fcgl_refits_use_external_partition_and_recompute_data_driven_priors(monkeypatch):
    from factorlasso import LassoModelType
    from factorlasso.linear_model import _preparation

    x, y = _panel()
    groups = pd.Series([7, 7], index=y.columns)
    settings = dict(
        model_type=LassoModelType.FACTOR_CLUSTER_GROUP_LASSO,
        auto_sign_constraints=True, auto_sign_method="conditional",
        auto_sign_use_fit_span=True, apply_ols_prior=True, reg_lambda=1.e-5,
        loss_normalization="weight_sum", edf_draws=3,
    )
    model = _edf(**settings)
    original_fit = LassoModel.fit
    seen = []

    def external_only(*args, **kwargs):
        pytest.fail("the supplied cluster partition must survive every refit")

    def record(self, *args, **kwargs):
        fitted = original_fit(self, *args, **kwargs)
        seen.append((self.clusters_, self.effective_span_, self.ols_betas_))
        return fitted

    monkeypatch.setattr(_preparation, "discover_response_clusters", external_only)
    monkeypatch.setattr(LassoModel, "fit", record)
    model.fit(x, y, span=36, external_clusters=groups)
    assert len(seen) == 4
    for clusters, span, priors in seen:
        pd.testing.assert_series_equal(groups, clusters)
        assert span == 36
        assert priors is not None
    assert not np.array_equal(seen[0][2], seen[-1][2])
    assert np.isfinite(model.estimation_result_.residual_var).all()
