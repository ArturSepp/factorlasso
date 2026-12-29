"""Public result types and estimator choices, plus private mode metadata."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

import numpy as np
import pandas as pd


class GroupPenalty(str, Enum):
    """Scale each block by relative or absolute group size."""

    NORMALIZED = "normalized"  #: Square root of the ratio of group size to group count.
    YUAN_LIN = "yuan_lin"  #: Square root of group size.


class ResidualVarianceEstimator(str, Enum):
    """Choose the residual variance reported by a fitted model."""

    IN_SAMPLE_MSE = "in_sample_mse"  #: Prepared solver mean square.
    WEIGHTED_HAT_TRACE = "weighted_hat_trace"  #: Active-design projection.
    EFFECTIVE_DOF = "effective_dof"  #: Conditional bootstrap of the full estimator.
    CENTRED = "centred"  #: Residual moment for covariance with the same fitted loadings.


class LossNormalization(str, Enum):
    """Choose the denominator of the weighted squared loss."""

    SAMPLE = "sample"  #: Number of rows in the panel.
    WEIGHT_SUM = "weight_sum"  #: Sum of the observation weights for each response.


class LassoModelType(Enum):
    """Supported sparse and ridge factor-model estimation methods."""
    # univariate estimators (no grouping, no clustering)
    LASSO = 1                   #: Standard L1 LASSO
    UNILASSO = 2                #: UniLasso — per-response univariate-guided
    # group estimator (user-defined partition)
    GROUP_LASSO = 3             #: Group LASSO with user-defined groups
    # cluster-based, discovered partition (HCGL / FCGL)
    HIERARCHICAL_CLUSTER_GROUP_LASSO = 4  #: HCGL — row-grouped penalty on discovered clusters
    FACTOR_CLUSTER_GROUP_LASSO = 5  #: FCGL — cluster-by-factor block penalty
    # cooperative (soft within-block sign coherence)
    COOPERATIVE_GROUP_LASSO = 6  #: coop-LASSO on user groups
    COOPERATIVE_CLUSTER_GROUP_LASSO = 7  #: coop-LASSO on discovered clusters
    RIDGE = 8                  #: Zero-centred squared-L2 regression, no restrictions


@dataclass(frozen=True)
class _ModeSpec:
    """What one estimator mode supports (private metadata, not configuration).

    The estimator's algorithms stay explicit in the solvers; this record only states which
    family a mode belongs to, so that validation, preparation, dispatch and the selectors
    read one table instead of repeating mode lists.

    Attributes
    ----------
    grouping : str
        ``"none"``, ``"user"`` (``group_data``) or ``"discovered"`` (clusters of the response
        dependence, or an external partition where accepted).
    solver : str or None
        ``"lasso"``, ``"group"``, ``"cooperative"``, ``"unilasso"`` or ``"ridge"``.
    block_mode : str or None
        Geometry of the group penalty: ``"row"`` (each response's loadings) or
        ``"cluster_factor"`` (a cluster's loadings on one factor).
    hard_constraints : bool
        Whether the solver enforces hard sign constraints, ``nonneg`` and loading bounds.
        UniLasso is a two-stage univariate-guided fit and the cooperative penalty handles
        signs softly through the positive and negative parts of beta, so sign inputs are
        rejected for those modes instead of being dropped silently. Ridge is an
        unconstrained, zero-centred baseline and rejects restrictions and priors.
    external_clusters : bool
        Whether ``fit`` accepts an externally supplied partition.
    lambda_path : bool
        Whether a DPP regularisation-path solver exists.
    single_response_lasso : bool
        Whether a single response reduces the group penalty to plain LASSO.
    """
    grouping: str
    solver: Optional[str]
    block_mode: Optional[str]
    hard_constraints: bool
    external_clusters: bool
    lambda_path: bool
    single_response_lasso: bool


_MODE_SPECS: Dict[LassoModelType, _ModeSpec] = {
    LassoModelType.LASSO: _ModeSpec(
        grouping="none", solver="lasso", block_mode=None, hard_constraints=True,
        external_clusters=False, lambda_path=False, single_response_lasso=False),
    LassoModelType.UNILASSO: _ModeSpec(
        grouping="none", solver="unilasso", block_mode=None, hard_constraints=False,
        external_clusters=False, lambda_path=False, single_response_lasso=False),
    LassoModelType.GROUP_LASSO: _ModeSpec(
        grouping="user", solver="group", block_mode="row", hard_constraints=True,
        external_clusters=False, lambda_path=True, single_response_lasso=True),
    LassoModelType.HIERARCHICAL_CLUSTER_GROUP_LASSO: _ModeSpec(
        grouping="discovered", solver="group", block_mode="row", hard_constraints=True,
        external_clusters=True, lambda_path=True, single_response_lasso=True),
    LassoModelType.FACTOR_CLUSTER_GROUP_LASSO: _ModeSpec(
        grouping="discovered", solver="group", block_mode="cluster_factor",
        hard_constraints=True, external_clusters=True, lambda_path=True,
        single_response_lasso=True),
    LassoModelType.COOPERATIVE_GROUP_LASSO: _ModeSpec(
        grouping="user", solver="cooperative", block_mode=None, hard_constraints=False,
        external_clusters=False, lambda_path=False, single_response_lasso=False),
    LassoModelType.COOPERATIVE_CLUSTER_GROUP_LASSO: _ModeSpec(
        grouping="discovered", solver="cooperative", block_mode=None, hard_constraints=False,
        external_clusters=False, lambda_path=False, single_response_lasso=False),
    LassoModelType.RIDGE: _ModeSpec(
        grouping="none", solver="ridge", block_mode=None, hard_constraints=False,
        external_clusters=False, lambda_path=False, single_response_lasso=False),
}

#: Behaviour of a ``model_type`` that is not a :class:`LassoModelType` member: no grouping,
#: no solver (``fit`` raises ``NotImplementedError``), and no rejected sign inputs.
_UNKNOWN_MODE = _ModeSpec(
    grouping="none", solver=None, block_mode=None, hard_constraints=True,
    external_clusters=False, lambda_path=False, single_response_lasso=False)


def _mode_spec(model_type) -> _ModeSpec:
    """The capabilities of ``model_type``; ``_UNKNOWN_MODE`` for a non-member."""
    return _MODE_SPECS.get(model_type, _UNKNOWN_MODE)


# Solvers that take no hard sign constraint (kept as the historical constant).
_MODES_WITHOUT_SIGN_CONSTRAINTS = tuple(
    mode for mode in LassoModelType if not _MODE_SPECS[mode].hard_constraints
)


@dataclass
class LassoEstimationResult:
    """
    Output container for LASSO / Group LASSO solver functions.

    Attributes
    ----------
    estimated_beta : np.ndarray, shape (N, M)
        Factor loadings.  NaN if solver failed.
    alpha : np.ndarray, shape (N,)
        EWMA-weighted mean of the *demeaned* residuals, per response.

        Important: this is **not** the regression intercept in the original
        ``y = α + Xβ + ε`` representation.  Because :func:`get_x_y_np` removes
        the conditional mean of both ``y`` and ``X`` before the solver runs,
        the model that is actually fitted is

            ``y_demeaned ≈ X_demeaned · β``       (no intercept term)

        and ``alpha`` here is computed *post-hoc* as the weighted mean of the
        residuals on the demeaned data, in the nominal-span EWMA norm
        (per-observation weight ``lambda^k``, the same norm as the solver
        loss; before v0.5.0 this diagnostic was inadvertently computed at an
        effective span of ``≈ 2·span``).  In particular:

        * If ``span is None`` (sample-mean demeaning), this quantity is
          identically zero by the OLS first-order condition.
        * If ``span`` is set (one-sided EWMA demeaning), this quantity is the
          leftover when the EWMA mean does not match the sample mean — i.e.
          a *finite-sample EWMA-demean residual*, not an intercept.

        ``LassoModel`` exposes this value as ``model.intercept_`` for
        backward compatibility; the **economic intercept** of the regression
        in original units is available separately as ``model.alpha_const_``.
    ss_total : np.ndarray, shape (N,)
        In-sample weighted mean square about the prepared response mean.
        Use ``response_var`` for the variance on the supplied data.
    ss_res : np.ndarray, shape (N,)
        In-sample weighted mean square of the solver residuals. Use
        ``residual_var`` for the variance on the supplied data.
    r2 : np.ndarray, shape (N,)
        R-squared computed from the two in-sample mean squares.
    residual_var : np.ndarray, shape (N,), optional
        Residual variance selected by the model. The default divides the
        original weighted residual sum of squares by weight mass minus the
        active-design weighted hat trace, including a fitted intercept if
        demeaned. Only this method floors the divisor at the mean weight.
        For covariance assembly, ``centred`` corrects only for the weighted
        mean when demeaned and uses the raw second moment otherwise.
        Other alternatives return the solver MSE or a bootstrap adjustment.
    response_var : np.ndarray, shape (N,), optional
        Variance about the weighted response mean with the finite-history
        correction, or the second moment about zero for uncentred fits.
        Model fits populate both arrays. Direct solver calls lack the
        original observations and leave both fields at None. Unavailable
        responses in a fit have NaN entries.
    n_floored_responses : int
        Number of residual divisors raised to the mean observed weight.
    effective_residual_fraction : np.ndarray, shape (N,), optional
        Ratio of weighted refitted residual dispersion to innovation
        dispersion for ``effective_dof``. Unidentified entries are NaN.
        Other methods and direct solver calls leave the field at None.
    """
    estimated_beta: np.ndarray
    alpha: np.ndarray
    ss_total: np.ndarray
    ss_res: np.ndarray
    r2: np.ndarray
    residual_var: Optional[np.ndarray] = None
    response_var: Optional[np.ndarray] = None
    n_floored_responses: int = 0
    effective_residual_fraction: Optional[np.ndarray] = None


@dataclass(frozen=True)
class LassoNowcastResult:
    """Immutable output of :meth:`LassoModel.nowcast`.

    Attributes
    ----------
    prediction : pd.DataFrame, shape (K, N)
        Target-period response nowcasts in the fitted return units.
    factor_component : pd.DataFrame, shape (K, N)
        Target factor returns multiplied by the fitted betas, before alpha.
    target_factors : pd.DataFrame, shape (K, M)
        Deep copy of the target factor frame in exact fitted factor order.
    stat_alpha : pd.Series, shape (N,)
        Terminal causal mean of original-unit residuals ``y - X @ beta``.
    betas : pd.DataFrame, shape (N, M)
        Deep copy of the fitted coefficients used by this nowcast.
    residuals : pd.DataFrame, shape (T, N)
        Deep copy of the fit-time original-unit residual snapshot.
    diagnostics : pd.DataFrame, shape (N, D)
        Per-response sample metadata and fitted solver diagnostics.
    """

    prediction: pd.DataFrame
    factor_component: pd.DataFrame
    target_factors: pd.DataFrame
    stat_alpha: pd.Series
    betas: pd.DataFrame
    residuals: pd.DataFrame
    diagnostics: pd.DataFrame
