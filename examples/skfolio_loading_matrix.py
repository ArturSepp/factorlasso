"""Fit a skfolio time-series factor model with non-negative FactorLasso loadings.

Run ``python -m pip install skfolio`` alongside factorlasso for this example.
The labelled synthetic returns share the same dates. Each row of the sign
matrix belongs to an asset and each column belongs to a factor.
"""

from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from factorlasso import LassoModel, LassoModelType

try:
    from skfolio.optimization import MeanRisk
    from skfolio.prior import BaseLoadingMatrix, TimeSeriesFactorModel
except ImportError as exc:
    raise ImportError("This example requires skfolio. Run python -m pip install skfolio") from exc


class FactorLassoLoadingMatrix(BaseLoadingMatrix):
    """Estimate all asset exposures in one fit.

    Parameters
    ----------
    lasso_model : LassoModel
        Configuration to clone on each fit.
    """

    def __init__(self, lasso_model: LassoModel):
        self.lasso_model = lasso_model

    def fit(
        self, X: pd.DataFrame, y: pd.DataFrame, **fit_params: Any
    ) -> "FactorLassoLoadingMatrix":
        """Return the fitted adapter with an asset-by-factor matrix and one intercept per asset."""
        from sklearn.base import clone

        # skfolio supplies assets as X and factors as y. FactorLasso regresses assets on factors.
        model = clone(self.lasso_model).fit(x=y, y=X)
        self.loading_matrix_ = model.coef_.to_numpy()
        self.intercepts_ = model.alpha_const_.to_numpy()
        return self


class Locals(Enum):
    LOADING_MATRIX = 1


def run_local(local: Locals) -> None:
    """Compare the skfolio adapter with a direct fit on the same panel."""
    from sklearn.base import clone

    if local is not Locals.LOADING_MATRIX:
        raise ValueError(f"Unknown local case: {local}")

    rng = np.random.default_rng(3)
    t, m, n = 240, 3, 8
    dates = pd.date_range("2005-01-31", periods=t, freq="ME")
    factors = pd.DataFrame(0.03 * rng.standard_normal((t, m)), index=dates,
                           columns=["equity", "rates", "credit"])
    beta = np.abs(rng.standard_normal((n, m))) * (rng.random((n, m)) < 0.6)
    assets = pd.DataFrame(factors.to_numpy() @ beta.T + 0.01 * rng.standard_normal((t, n)),
                          index=dates, columns=[f"a{i}" for i in range(n)])
    signs = pd.DataFrame(1.0, index=assets.columns, columns=factors.columns)
    base = LassoModel(model_type=LassoModelType.LASSO, reg_lambda=1e-6,
                      factors_beta_loading_signs=signs)

    prior = TimeSeriesFactorModel(loading_matrix_estimator=FactorLassoLoadingMatrix(base))
    prior.fit(assets, factors=factors)
    fitted = prior.loading_matrix_estimator_
    direct = clone(base).fit(x=factors, y=assets)
    np.testing.assert_array_equal(fitted.loading_matrix_, direct.coef_.to_numpy())
    np.testing.assert_array_equal(fitted.intercepts_, direct.alpha_const_.to_numpy())
    assert fitted.loading_matrix_.shape == (n, m)
    assert fitted.loading_matrix_.min() >= -1e-5
    print(f"Loadings {fitted.loading_matrix_.shape}, minimum {fitted.loading_matrix_.min():.6f}")
    print("Loadings and intercepts match the direct fit.")

    # The same factor model can supply the prior to a skfolio optimiser.
    MeanRisk(prior_estimator=prior).fit(assets, factors=factors)


if __name__ == '__main__':
    run_local(local=Locals.LOADING_MATRIX)
