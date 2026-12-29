"""Fit, inspect and predict with a labelled factor model.

Choose a :class:`LassoModelType`, fit :class:`LassoModel` and inspect its summary and loadings.
The eight modes cover LASSO, ridge, UniLasso, supplied groups, hierarchical clustering group
LASSO (HCGL), factor-cluster group LASSO (FCGL) and two cooperative variants. Compare a
regularisation path or nowcast responses from future factor observations.

Pooled loading shrinkage, bootstrap refits, test inversion and array solvers are separate
operations. All public names are also exported from :mod:`factorlasso`.
"""

from factorlasso.linear_model._types import (
    GroupPenalty, LossNormalization, ResidualVarianceEstimator,
    LassoEstimationResult, LassoModelType, LassoNowcastResult,
)
from factorlasso.linear_model._estimator import LassoModel
from factorlasso.linear_model._pooled_shrinkage import (
    PooledLoadingShrinkageResult, fit_pooled_loading_shrinkage,
)
from factorlasso.linear_model._bootstrap import FactorBootstrapResult, bootstrap_factor_betas
from factorlasso.linear_model._test_inversion import (
    FactorTestInversion, FactorTestInversionResult, TestInversionCalibration,
    calibrate_inversion_tests,
)
from factorlasso.linear_model._solvers.cooperative import (
    solve_cooperative_group_lasso_cvx_problem,
)
from factorlasso.linear_model._solvers.group_lasso import (
    solve_group_lasso_cvx_problem, solve_group_lasso_path,
)
from factorlasso.linear_model._solvers.lasso import solve_lasso_cvx_problem
from factorlasso.linear_model._solvers.unilasso import solve_unilasso_cvx_problem

__all__ = [
    "PooledLoadingShrinkageResult", "fit_pooled_loading_shrinkage",
    "FactorTestInversion",
    "FactorTestInversionResult",
    "TestInversionCalibration",
    "calibrate_inversion_tests",
    "FactorBootstrapResult",
    "bootstrap_factor_betas",
    "LassoEstimationResult",
    "LassoModel",
    "LassoModelType",
    "LassoNowcastResult",
    "solve_cooperative_group_lasso_cvx_problem",
    "solve_group_lasso_cvx_problem",
    "solve_group_lasso_path",
    "solve_lasso_cvx_problem",
    "solve_unilasso_cvx_problem",
    "GroupPenalty",
    "LossNormalization",
    "ResidualVarianceEstimator",
]
