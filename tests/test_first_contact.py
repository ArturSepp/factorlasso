"""First calls to the estimator, including diagnostics before solver work begins."""

from typing import Callable

import numpy as np
import pandas as pd
import pytest

from factorlasso import LassoModel, LassoModelType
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
