"""Check the transition notice for the fitted fields still accepted in 1.x."""

import warnings
from dataclasses import fields, replace

import numpy as np
import pytest

from factorlasso import LassoModel, LassoModelCV, LassoModelDiagonalityCV


@pytest.mark.parametrize("cls, count", [
    (LassoModel, 13),
    (LassoModelCV, 4),
    (LassoModelDiagonalityCV, 8),
])
def test_fitted_constructor_notice(cls, count):
    """Warn once for non-None fitted arguments, including false and zero."""
    names = [f.name for f in fields(cls) if f.init and f.name.endswith("_")]
    assert len(names) == count
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        cls()
        cls(**dict.fromkeys(names))

    for name in names:
        with pytest.warns(FutureWarning, match=r"2\.0") as caught:
            model = cls(**{name: False})
        assert len(caught) == 1
        assert caught[0].filename == __file__
        assert name in str(caught[0].message)
        assert getattr(model, name) is False

    with pytest.warns(FutureWarning, match=r"2\.0") as caught:
        original = cls(**dict.fromkeys(names, 0))
    assert len(caught) == 1
    with pytest.warns(FutureWarning, match=r"2\.0"):
        copied = replace(original)
    assert all(getattr(copied, name) == 0 for name in names)


def test_fitted_model_copy_starts_fresh_while_replace_carries_state():
    """Check the migration example with fitted coefficients and a new penalty."""
    x = np.random.default_rng(42).standard_normal((48, 2))
    fitted = LassoModel(reg_lambda=0.01).fit(x, x[:, :1])
    assert fitted.coef_ is not None
    with pytest.warns(FutureWarning, match="coef_") as caught:
        carried = replace(fitted, reg_lambda=0.02)
    assert len(caught) == 1
    assert carried.coef_ is fitted.coef_

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        fresh = fitted.copy({"reg_lambda": 0.02})
    assert fresh.reg_lambda == carried.reg_lambda == 0.02
    assert fresh.coef_ is None
    assert fitted.reg_lambda == 0.01
