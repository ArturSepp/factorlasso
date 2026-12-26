"""Check how a hard zero and a prior change two funds' estimated loadings.

The factors are orthogonal with unit second moments. Under the mean squared
loss, each unconstrained slope moves towards its target by at most half the
penalty. The example checks both fits against that independent calculation.
"""

from enum import Enum

import numpy as np
import pandas as pd
from factorlasso import LassoModel

REG_LAMBDA = 0.2


class Locals(Enum):
    QUICKSTART = 1


def run_local(local: Locals) -> None:
    """Fit the two models and check the loadings against the closed form."""
    if local is not Locals.QUICKSTART:
        raise ValueError(f"Unknown local case: {local}")

    x = pd.DataFrame({"Market": [-1.0, -1.0, 1.0, 1.0] * 8,
                      "Style": [-1.0, 1.0, -1.0, 1.0] * 8})
    y = pd.DataFrame({"FundA": 0.8 * x.Market + 0.2 * x.Style,
                      "FundB": 0.3 * x.Market + 0.6 * x.Style})

    # NaN leaves a sign free. Zero excludes a loading and 1 requires a non-negative loading.
    signs = pd.DataFrame([[np.nan, 0.0], [1.0, np.nan]], index=y.columns, columns=x.columns)
    prior = pd.DataFrame([[np.nan, np.nan], [np.nan, 0.6]], index=y.columns, columns=x.columns)

    plain = LassoModel(reg_lambda=REG_LAMBDA).fit(x=x, y=y)
    informed = LassoModel(reg_lambda=REG_LAMBDA,
                          factors_beta_loading_signs=signs,
                          factors_beta_prior=prior).fit(x=x, y=y)

    table = pd.concat({"plain": plain.coef_, "signs and prior": informed.coef_}, axis=1)
    print((table.round(2) + 0.0).to_string())

    slopes = np.linalg.lstsq(x.to_numpy(), y.to_numpy(), rcond=None)[0].T

    def shrink(centre: np.ndarray) -> np.ndarray:
        delta = slopes - centre
        return centre + np.sign(delta) * np.maximum(np.abs(delta) - REG_LAMBDA / 2.0, 0.0)

    expected_plain = shrink(np.zeros_like(slopes))
    expected_informed = shrink(np.nan_to_num(prior.to_numpy()))
    expected_informed[0, 1] = 0.0  # FundA cannot hold Style.
    np.testing.assert_allclose(plain.coef_.to_numpy(), expected_plain, atol=1e-6, rtol=0)
    np.testing.assert_allclose(informed.coef_.to_numpy(), expected_informed, atol=1e-6, rtol=0)


if __name__ == '__main__':
    run_local(local=Locals.QUICKSTART)
