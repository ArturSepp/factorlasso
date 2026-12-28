"""First calls to the estimator, including diagnostics before solver work begins."""

from enum import Enum
from typing import Callable

import numpy as np
import pandas as pd
import pytest

from factorlasso import (
    ClusterCorrelationTransform, ClusterSmootherType, DependenceMeasure, DistanceTransform,
    LassoModel, LassoModelCV, LassoModelDiagonalityCV, LassoModelType,
)
from factorlasso.linear_model._settings import coerce_score_inputs
from factorlasso.linear_model._solvers.cooperative import solve_cooperative_group_lasso_cvx_problem
from factorlasso.linear_model._solvers.group_lasso import solve_group_lasso_cvx_problem
from factorlasso.linear_model._solvers.lasso import solve_lasso_cvx_problem
from factorlasso.linear_model._solvers.unilasso import solve_unilasso_cvx_problem


def test_repr_only_shows_changed_settings() -> None:
    assert repr(LassoModel()) == "LassoModel()"
    assert repr(LassoModel(reg_lambda=1e-3)) == "LassoModel(reg_lambda=0.001)"
    model = LassoModel(solver_fallbacks=["SCS"], span_freq_dict={"ME": 12}, reg_lambda=0)
    assert repr(model) == (
        "LassoModel(reg_lambda=0, span_freq_dict=<dict 1>, solver_fallbacks=<list 1>)"
    )


@pytest.mark.parametrize("setting, member", [
    ("model_type", LassoModelType.RIDGE),
    ("distance_transform", DistanceTransform.ARCCOS),
    ("dependence_measure", DependenceMeasure.SPEARMAN),
    ("cluster_correlation_transform", ClusterCorrelationTransform.REMOVE_PC1),
    ("cluster_smoother_type", ClusterSmootherType.PARTITION_BONUS),
])
def test_repr_shows_enum_names(setting: str, member: Enum) -> None:
    model = LassoModel(**{setting: member})
    assert repr(model) == f"LassoModel({setting}={member!s})"


def test_repr_keeps_fitted_state_private() -> None:
    rng = np.random.default_rng(20261226)
    x = pd.DataFrame(rng.standard_normal((60, 4)))
    y = pd.DataFrame(rng.standard_normal((60, 10)))
    signs = pd.DataFrame(1.0, index=y.columns, columns=x.columns)
    model = LassoModel(factors_beta_loading_signs=signs)
    before = repr(model)
    model.fit(x, y)
    assert repr(model) == before == "LassoModel(factors_beta_loading_signs=<DataFrame 10x4>)"
    assert len(before) < 300 and "coef_" not in before
    assert model.get_params()["factors_beta_loading_signs"] is signs


def test_repr_summarises_series_and_arrays_without_comparing_elements() -> None:
    model = LassoModel(group_data=pd.Series(["a", "b"]), factors_beta_prior=np.eye(2))
    assert repr(model) == "LassoModel(group_data=<Series 2>, factors_beta_prior=<ndarray 2x2>)"


@pytest.mark.parametrize("value", ["lasso", None, ["RIDGE"]])
def test_bad_mode_names_all_choices(value: object) -> None:
    with pytest.raises(ValueError) as error:
        LassoModel(model_type=value)
    text = str(error.value)
    assert repr(value) in text and "LassoModelType" in text
    assert all(member.name in text for member in LassoModelType)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf, -np.inf, "1", True, None, 1j])
@pytest.mark.parametrize("at_fit", [False, True])
def test_bad_penalty_names_the_value(value: object, at_fit: bool) -> None:
    with pytest.raises(ValueError, match="reg_lambda") as error:
        if at_fit:
            model = LassoModel()
            model.set_params(reg_lambda=value)
            model.fit(np.eye(15), np.arange(15.0))
        else:
            LassoModel(reg_lambda=value)
    assert repr(value) in str(error.value)


@pytest.mark.parametrize("solver", [solve_lasso_cvx_problem, solve_unilasso_cvx_problem])
def test_solver_reports_panel_shapes(solver: Callable) -> None:
    x, y = np.ones((8, 2)), np.ones((7, 3))
    with pytest.raises(ValueError) as error:
        solver(x, y)
    assert all(str(a.shape) in str(error.value) for a in (x, y))


@pytest.mark.parametrize("solver", [
    solve_group_lasso_cvx_problem, solve_cooperative_group_lasso_cvx_problem,
])
@pytest.mark.parametrize("groups", [np.ones(3), np.ones((4, 2))])
def test_group_solver_reports_all_shapes(solver: Callable, groups: np.ndarray) -> None:
    x, y = np.ones((8, 2)), np.ones((8, 3))
    with pytest.raises(ValueError) as error:
        solver(x, y, groups)
    assert all(str(a.shape) in str(error.value) for a in (x, y, groups))


def _selection_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label the same arrays that coerce_fit_inputs would construct."""
    rng = np.random.default_rng(20261226)
    x = rng.standard_normal((120, 3))
    y = x @ rng.standard_normal((3, 6)) + rng.standard_normal((120, 6))
    return (pd.DataFrame(x, columns=[f"x{i}" for i in range(3)]),
            pd.DataFrame(y, columns=[f"y{i}" for i in range(6)]))


@pytest.mark.parametrize("setting", ["factors_beta_loading_signs", "factors_beta_prior",
                                     "group_data"])
@pytest.mark.parametrize("case", ["array", "list", "missing"])
def test_labelled_settings(setting: str, case: str) -> None:
    x, y = _selection_panel()
    grouped = setting == "group_data"
    model_type = LassoModelType.GROUP_LASSO if grouped else LassoModelType.LASSO
    valid = (pd.Series([0, 0, 0, 1, 1, 1], index=y.columns) if grouped
             else pd.DataFrame(1.0, index=y.columns, columns=x.columns))
    if case == "missing":
        bad = valid.rename(index=lambda label: "other_" + label)
        with pytest.raises(ValueError, match=setting) as error:
            LassoModel(model_type=model_type, **{setting: bad}).fit(x, y)
        message = str(error.value)
        assert "response" in message and "6" in message and "y4" in message and "y5" not in message
        extra = valid.reindex(["extra", *reversed(y.columns)])
        model = LassoModel(model_type=model_type, **{setting: extra}).fit(x, y)
        assert model.get_params()[setting] is extra
        if not grouped:
            incomplete = valid.drop(columns="x1")
            with pytest.raises(ValueError, match=setting) as error:
                LassoModel(**{setting: incomplete}).fit(x, y)
            assert "factor" in str(error.value) and "x1" in str(error.value)
    else:
        bad = valid.to_numpy() if case == "array" else valid.to_numpy().tolist()
        with pytest.raises(TypeError, match=setting) as error:
            LassoModel(model_type=model_type, **{setting: bad}).fit(x.to_numpy(), y.to_numpy())
        message = str(error.value)
        assert type(bad).__name__ in message
        assert ("Series" if grouped else "DataFrame") in message
        assert "y0" in message and (grouped or "x0" in message)
        if grouped:
            # Neither plain LASSO nor the single-response fallback reads group_data.
            LassoModel(group_data=bad).fit(x, y)
            LassoModel(model_type=model_type, group_data=bad).fit(x, y.iloc[:, 0])


@pytest.mark.parametrize("selector", [LassoModelCV, LassoModelDiagonalityCV])
@pytest.mark.parametrize("inputs", ["arrays", "one_factor", "mixed"])
def test_selector_input_types_at_every_entry_point(selector: type, inputs: str) -> None:
    x, y = _selection_panel()
    if inputs == "one_factor":
        x = x.iloc[:, :1]
    options = dict(lambdas=[1e-5, 1e-3], n_splits=3)
    reference = selector(**options).fit(x, y)
    raw_x = x.to_numpy()
    if inputs == "one_factor":
        raw_x = raw_x[:, 0]
    raw_y = y if inputs == "mixed" else y.to_numpy()
    actual = selector(**options).fit(raw_x, raw_y)
    assert actual.best_lambda_ == reference.best_lambda_
    pd.testing.assert_frame_equal(actual.best_model_.coef_, reference.best_model_.coef_,
                                  check_exact=True)
    pd.testing.assert_frame_equal(actual.predict(raw_x), reference.predict(x), check_exact=True)
    assert actual.score(raw_x, raw_y) == reference.score(x, y)
    if inputs == "one_factor":
        pd.testing.assert_frame_equal(actual.predict(x.iloc[:, 0]), reference.predict(x))
        assert actual.score(x.iloc[:, 0], y) == reference.score(x, y)


@pytest.mark.parametrize("selector", [LassoModelCV, LassoModelDiagonalityCV])
def test_selector_array_scores_keep_fitted_labels(selector: type) -> None:
    x, y = _selection_panel()
    x.columns = ["market", "credit", "rates"]
    y.columns = ["fund" + label for label in y.columns]
    x.index = y.index = pd.bdate_range("2020-01-02", periods=len(x))
    fitted = selector(lambdas=[1e-4], n_splits=3).fit(x.to_numpy(), y)
    assert fitted.best_model_.x_.index.equals(y.index)
    labelled = selector(lambdas=[1e-4], n_splits=3).fit(x, y)
    expected = labelled.score(x, y)
    assert np.isfinite(expected)
    for raw_x, raw_y in [(x.to_numpy(), y), (x, y.to_numpy()), (x.to_numpy(), y.to_numpy())]:
        aligned_x, aligned_y = coerce_score_inputs(raw_x, raw_y, labelled.best_model_.coef_)
        both_arrays = isinstance(raw_x, np.ndarray) and isinstance(raw_y, np.ndarray)
        pd.testing.assert_frame_equal(
            aligned_x, x.reset_index(drop=True) if both_arrays else x, check_exact=True
        )
        pd.testing.assert_frame_equal(
            aligned_y, y.reset_index(drop=True) if both_arrays else y, check_exact=True
        )
        # Residual correlations can round differently across array layouts on macOS.
        np.testing.assert_array_max_ulp(labelled.score(raw_x, raw_y), expected, maxulp=8)
