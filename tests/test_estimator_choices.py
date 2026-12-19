"""Public estimator choices preserve string inputs, cloning and fitted diagnostics."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import factorlasso as fl


@pytest.fixture
def panel():
    rng = np.random.default_rng(23)
    x = pd.DataFrame(rng.normal(size=(60, 2)), columns=["x", "z"])
    beta = np.array([[1., 1.], [.9, 1.], [1., .8], [-1., .5], [-1., .4], [-1., .5]])
    y = pd.DataFrame(x.to_numpy() @ beta.T + .05 * rng.normal(size=(60, 6)))
    groups = pd.Series(["a"] * 3 + ["b"] * 3, index=y.columns)
    return x, y, groups


@pytest.mark.parametrize("setting,owner,choice,values", [
    ("group_penalty", "linear_model", "GroupPenalty", ("normalized", "yuan_lin")),
    ("loss_normalization", "linear_model", "LossNormalization", ("sample", "weight_sum")),
    ("auto_sign_method", "priors", "AutoSignMethod",
     ("single_factor_sign_guided", "multi_factor_sign_guided")),
    ("auto_sign_variance", "priors", "SignVariance", ("independent", "date")),
    ("auto_sign_on_unidentified", "utils", "UnidentifiedPolicy", ("raise", "release")),
    ("expert_prior_bound_centre", "priors", "PriorBoundCentre", ("prior", "floor")),
    ("expert_prior_bound_scope", "priors", "PriorBoundScope", ("all", "named")),
    ("expert_prior_budget_rule", "priors", "BudgetRule", ("n_std", "cluster_mean")),
])
def test_estimator_choice(panel, setting, owner, choice, values):
    """Check both values, the original default and error handling on an applicable fit."""
    x, y, groups = panel
    enum = getattr(fl, choice)
    assert enum is getattr(getattr(fl, owner), choice)
    assert {member.name: member.value for member in enum} == {v.upper(): v for v in values}
    default = fl.LassoModel().get_params()[setting]
    assert type(default) is str and default == values[0]
    options = dict(model_type=fl.LassoModelType.GROUP_LASSO, group_data=groups, reg_lambda=.01,
                   apply_ols_prior=True, auto_sign_constraints=True, expert_prior_bound_n_std=1.,
                   factor_for_prior={i: "x" for i in y.columns[:-1]})
    if setting == "auto_sign_on_unidentified":
        options["auto_sign_method"] = fl.AutoSignMethod.MULTI_FACTOR_SIGN_GUIDED
    for member in enum:
        model = fl.LassoModel(**options, **{setting: member})
        assert clone(model).get_params()[setting] is member
        model.fit(x, y)
        reference = fl.LassoModel(**options, **{setting: member.value}).fit(x, y)
        assert model.get_params()[setting] is member
        assert clone(reference).set_params(**{setting: member}).get_params()[setting] is member
        assert np.isfinite(model.coef_).all().all()
        pd.testing.assert_frame_equal(model.coef_, reference.coef_, atol=1e-7, rtol=0)
        pd.testing.assert_frame_equal(model.penalty_centre_, reference.penalty_centre_)
        pd.testing.assert_frame_equal(model.prior_lower_bounds_, reference.prior_lower_bounds_)
        pd.testing.assert_frame_equal(model.derived_signs_, reference.derived_signs_)
        assert type(model.auto_sign_method_) is str
        assert model.auto_sign_method_ == reference.auto_sign_method_
        assert not any(isinstance(value, enum) for name, value in vars(model).items()
                       if name.endswith("_"))
    with pytest.raises(ValueError, match=setting):
        fl.LassoModel(**options, **{setting: "unknown"}).fit(x, y)


def test_penalty_choices_in_group_path_and_solvers(panel):
    """Exercise both direct solvers and shared path construction with unequal date weights."""
    x, y, groups = panel
    enum = dict(group_penalty=fl.GroupPenalty.YUAN_LIN,
                loss_normalization=fl.LossNormalization.WEIGHT_SUM)
    raw = {key: member.value for key, member in enum.items()}
    inputs = (x.to_numpy(), y.to_numpy(), pd.get_dummies(groups, dtype=float).to_numpy())
    for solve in (fl.solve_group_lasso_cvx_problem, fl.solve_cooperative_group_lasso_cvx_problem):
        fitted = solve(*inputs, reg_lambda=.01, span=15, **enum)
        expected = solve(*inputs, reg_lambda=.01, span=15, **raw)
        np.testing.assert_allclose(fitted.estimated_beta, expected.estimated_beta)
        with pytest.raises(ValueError, match="group_penalty"):
            solve(*inputs, group_penalty="unknown")
    model = fl.LassoModel(model_type=fl.LassoModelType.GROUP_LASSO, group_data=groups,
                          span=15, **enum)
    path = model.fit_reg_lambda_path(x, y, reg_lambdas=[.01, .05])
    for fit, penalty in zip(path, [.01, .05]):
        expected = clone(model).set_params(**raw, reg_lambda=penalty).fit(x, y)
        pd.testing.assert_frame_equal(fit.coef_, expected.coef_, atol=1e-5, rtol=0)
        assert fit.group_penalty is enum["group_penalty"]
        assert fit.loss_normalization is enum["loss_normalization"]


def test_sign_choices_in_public_helpers(panel):
    """Shared helpers accept the same members and expose canonical string diagnostics."""
    x, y, groups = panel
    for variance in fl.SignVariance:
        args = dict(x=x, y=y)
        signs = fl.derive_sign_constraints(**args, variance_estimator=variance)
        reference = fl.derive_sign_constraints(**args, variance_estimator=variance.value)
        pd.testing.assert_frame_equal(signs, reference)
    for policy in fl.UnidentifiedPolicy:
        result = fl.compute_ragged_pooled_sign_gate(x, y, groups, on_unidentified=policy)
        expected = fl.compute_ragged_pooled_sign_gate(x, y, groups, on_unidentified=policy.value)
        pd.testing.assert_frame_equal(result.restrictions, expected.restrictions)
        assert result.on_unidentified == policy.value
        assert type(result.on_unidentified) is str
