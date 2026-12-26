"""Public constructor contracts for the estimator and its selectors."""

import inspect
import re
from dataclasses import fields, replace

import numpy as np
import pytest
from sklearn.base import clone

from factorlasso import LassoModel, LassoModelCV, LassoModelDiagonalityCV, LassoModelType


@pytest.mark.parametrize("cls", [LassoModel, LassoModelCV, LassoModelDiagonalityCV])
def test_signature_contains_only_documented_settings(cls):
    """Match the signature, dataclass settings and numpydoc order."""
    params = inspect.signature(cls).parameters
    settings = [f.name for f in fields(cls) if not f.name.endswith("_")]
    assert list(params) == settings
    section = inspect.getdoc(cls).split("\nParameters\n")[1].split("\nAttributes\n")[0]
    assert re.findall(r"^(\w+) :", section, flags=re.MULTILINE) == settings
    positional = ["model_type", "group_data", "reg_lambda"] if cls is LassoModel else settings
    for name, param in params.items():
        expected = (inspect.Parameter.POSITIONAL_OR_KEYWORD if name in positional
                    else inspect.Parameter.KEYWORD_ONLY)
        assert param.kind == expected


@pytest.mark.parametrize("cls", [LassoModel, LassoModelCV, LassoModelDiagonalityCV])
def test_fitted_state_is_never_an_argument(cls):
    """Reject even an explicit None for every fitted field."""
    for f in fields(cls):
        if f.name.endswith("_"):
            for value in (None, False, 0):
                with pytest.raises(TypeError, match=f.name):
                    cls(**{f.name: value})


def test_positional_prefix_and_clone():
    """Keep the original first three arguments and clone unmodified settings."""
    model = LassoModel(LassoModelType.LASSO, None, 1e-4)
    assert model.reg_lambda == 1e-4
    spans = {"ME": 12}
    configured = LassoModel(reg_lambda=1e-4, span_freq_dict=spans, demean=False)
    assert configured.get_params()["span_freq_dict"] is spans
    assert clone(configured).get_params() == configured.get_params()
    with pytest.raises(TypeError):
        LassoModel(LassoModelType.LASSO, None, 1e-4, None)


def test_replace_and_copy_start_unfitted():
    """A changed penalty must not retain coefficients from the original fit."""
    x = np.random.default_rng(42).standard_normal((48, 2))
    fitted = LassoModel(reg_lambda=0.01).fit(x, x[:, :1])
    assert fitted.coef_ is not None
    for fresh in (replace(fitted, reg_lambda=0.02), fitted.copy({"reg_lambda": 0.02})):
        assert fresh.reg_lambda == 0.02
        assert fresh.coef_ is None
    assert fitted.reg_lambda == 0.01
    assert fitted.coef_ is not None


@pytest.mark.parametrize("selector", [LassoModelCV, LassoModelDiagonalityCV])
def test_replace_selector_preserves_settings_and_resets_fitted_state(selector):
    """A replacement must select and refit its own model before predicting."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal((144, 3))
    y = x @ rng.standard_normal((3, 4)) + rng.standard_normal((144, 4))
    fitted = selector(lambdas=[0.01], n_splits=3).fit(x, y)
    original_model = fitted.best_model_
    assert original_model is not None
    fresh = replace(fitted, lambdas=[0.02])
    assert fresh.n_splits == fitted.n_splits
    assert all(getattr(fresh, f.name) is None for f in fields(fresh) if f.name.endswith("_"))
    with pytest.raises(RuntimeError, match="refit"):
        fresh.predict(x)
    fresh.fit(x, y)
    assert fresh.best_lambda_ == 0.02
    assert fresh.best_model_ is not None and fresh.best_model_ is not original_model
    assert fitted.best_model_ is original_model and fitted.best_lambda_ == 0.01
