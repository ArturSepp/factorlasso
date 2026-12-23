"""Why did the Style loading move? Four fits on the same dimensionless synthetic panel.

Run with python examples/prior_decisions.py. Try changing REG_LAMBDA.
The 32 rows are complete, equally weighted and centred. There is no annualisation.
"""
from enum import Enum
import numpy as np
import pandas as pd

import factorlasso as fl


REG_LAMBDA = 0.2


class Locals(Enum):
    PRIOR_DECISIONS = 1


def run_local(local: Locals):
    """Compare a plain fit, an automatic target, a named target and a hard zero."""
    if local is not Locals.PRIOR_DECISIONS:
        raise ValueError(f'Unknown local case: {local}')
    x = pd.DataFrame({"Market": [-1., -1., 1., 1.] * 8,
                      "Style": [-1., 1., -1., 1.] * 8})
    y = pd.DataFrame({"Fund": 0.8 * x.Market + 0.2 * x.Style})
    automatic = dict(apply_ols_prior=True)
    named = dict(**automatic, factor_for_prior={"Fund": "Style"})
    signs = pd.DataFrame([[np.nan, 0.]], index=y.columns, columns=x.columns)
    cases = {
        "Plain": {},
        "Automatic": automatic,
        "Named": named,
        "Named + hard zero": dict(**named, factors_beta_loading_signs=signs),
    }
    fits = {case: fl.LassoModel(reg_lambda=REG_LAMBDA, **options).fit(x, y)
            for case, options in cases.items()}
    betas = pd.DataFrame({case: model.coef_.loc["Fund"] for case, model in fits.items()}).T
    targets = pd.DataFrame({case: model.penalty_centre_.loc["Fund"]
                            for case, model in fits.items()}).T
    print(f"Where does the penalty pull each loading at lambda = {REG_LAMBDA:g}?")
    print(pd.concat({"Penalty centre": targets, "Fitted": betas}, axis=1).round(3).to_string())
    print("Market wins on R². Naming Style moves the target to its OLS slope.")
    print("The hard zero then blocks Style even though the selected slope is positive.")

    # On this orthogonal design each slope moves toward its target by at most lambda/2.
    slopes = np.linalg.lstsq(x, y, rcond=None)[0].ravel()
    centres = np.array([[0., 0.], [slopes[0], 0.], [0., slopes[1]], [0., 0.]])
    np.testing.assert_allclose(targets, centres, atol=1e-10, rtol=0)
    delta = slopes - centres
    expected = centres + np.sign(delta) * np.maximum(np.abs(delta) - REG_LAMBDA / 2, 0.)
    expected[-1, 1] = 0.
    np.testing.assert_allclose(betas, expected, atol=1e-6, rtol=0)
    blocked = fits["Named + hard zero"]
    assert np.isclose(blocked.ols_beta_prior_.at["Fund", "Style"], 0.2)
    assert blocked.effective_beta_prior_.at["Fund", "Style"] == 0.


if __name__ == '__main__':
    run_local(local=Locals.PRIOR_DECISIONS)
