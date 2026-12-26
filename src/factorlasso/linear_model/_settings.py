"""Validation of the estimator configuration and resolution of per-fit settings.

Construction checks the mode and its settings. Each fit rechecks the penalty and
mode-dependent settings because ``set_params`` can change them. The estimator and
selectors convert input panels to frames. Settings retain the values the caller supplied.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import fields
from numbers import Real
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd

from factorlasso.priors._ols import _validate_prior_selection_type
from factorlasso.cluster._smoothing import ClusterSmootherType
from factorlasso.cluster._hierarchical import (
    VALID_LINKAGE_METHODS, ClusterCorrelationTransform, DistanceTransform,
)
from factorlasso.cluster._dependence import DependenceMeasure
from factorlasso.linear_model._solvers.common import (
    _validate_group_penalty, _validate_loss_normalization,
)
from factorlasso.linear_model._types import (
    GroupPenalty, LassoModelType, LossNormalization, _mode_spec,
)
from factorlasso.priors._bounds import _validate_expert_bound_settings
from factorlasso.priors._budget_modes import BudgetRule
from factorlasso.priors._signs import AutoSignMethod, SignVariance
from factorlasso.utils._pooled_inputs import UnidentifiedPolicy
from factorlasso.utils._ewm import _validate_span
from factorlasso.linear_model._exclusions import validate_exclusion_settings


def warn_fitted_constructor_args(model) -> None:
    """Give callers one notice for the fitted state accepted by the 1.x constructor."""
    supplied = [
        f.name for f in fields(model)
        if f.init and f.name.endswith("_") and getattr(model, f.name) is not None
    ]
    if supplied:
        warnings.warn(
            f"{type(model).__name__} received fitted state ({', '.join(supplied)}). "
            "FactorLasso 2.0 removes fitted-state constructor arguments. "
            "Pass only settings and call fit to compute fitted state.",
            FutureWarning,
            stacklevel=4,
        )


def _selected_prior_factors(value) -> tuple:
    """Validate a scalar or ordered factor list without mutating estimator parameters."""
    if pd.api.types.is_scalar(value):
        return () if pd.isna(value) else (value,)
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError('factor_for_prior requires a scalar label or nonempty list/tuple')
    if any(not pd.api.types.is_scalar(label) or pd.isna(label) for label in value):
        raise ValueError('factor_for_prior selections require nonmissing scalar labels')
    if pd.Index(value).has_duplicates:
        raise ValueError('factor_for_prior selections must contain unique factors')
    return tuple(value)


def expert_bounds_enabled(model) -> bool:
    """Whether the fit resolves individual expert floors (by standard errors or budgets)."""
    return (model.expert_prior_bound_n_std is not None
            or model.expert_prior_exposure_budget is not None
            or model.expert_prior_budget_rule == BudgetRule.CLUSTER_MEAN)


def validate_loss_mode(model) -> None:
    """Reject invalid or unsupported objective conventions, including after mutation."""
    _validate_loss_normalization(model.loss_normalization)
    if (model.model_type == LassoModelType.UNILASSO
            and model.loss_normalization != LossNormalization.SAMPLE):
        raise ValueError('UNILASSO uses its existing unweighted two-stage loss; '
                         'loss_normalization must be sample')


def validate_reg_lambda(model) -> None:
    """Require a finite nonnegative penalty, allowing the exact ridge limit."""
    value = model.reg_lambda
    ridge = model.model_type is LassoModelType.RIDGE
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        if 0 <= value < np.inf or (ridge and value == np.inf):
            return
    allowed = "nonnegative or positive infinity" if ridge else "finite and nonnegative"
    raise ValueError(f"reg_lambda must be real and {allowed}, got {value!r}")


def validate_ridge_mode(model) -> None:
    """Keep ridge an explicit zero-centred, unconstrained quadratic baseline."""
    if model.model_type != LassoModelType.RIDGE:
        return
    for name in ('auto_sign_constraints', 'auto_sign_adaptive_weights', 'apply_ols_prior',
                 'nonneg'):
        if getattr(model, name):
            raise ValueError(f'{name} is not supported by the RIDGE baseline')
    for name in ('factors_beta_loading_signs', 'factors_beta_prior', 'factor_for_prior',
                 'group_data', 'n_clusters', 'excluded_factors', 'auto_sign_excluded_factors',
                 'expert_prior_bound_n_std', 'expert_prior_exposure_budget'):
        if getattr(model, name) is not None:
            raise ValueError(f'{name} is not supported by the RIDGE baseline')
    if model.l1_weight != 0.0 or model.group_penalty != GroupPenalty.NORMALIZED:
        raise ValueError('RIDGE takes no group or L1 penalty; keep their default settings')
    if model.expert_prior_budget_rule != 'n_std':
        raise ValueError('expert_prior_budget_rule is not supported by the RIDGE baseline')


def validate_sign_inputs_mode(model) -> None:
    """Reject hard sign inputs for the solvers that cannot enforce them."""
    validate_exclusion_settings(model)
    if _mode_spec(model.model_type).hard_constraints:
        return
    if model.factors_beta_loading_signs is not None:
        raise ValueError(
            'factors_beta_loading_signs is not supported by the '
            f'{model.model_type.name} solver, which takes no sign constraint'
        )
    if model.nonneg:
        raise ValueError(
            f'nonneg=True is not supported by the {model.model_type.name} solver, '
            'which takes no sign constraint'
        )


def validate_ols_prior_mode(model) -> None:
    """Reject ambiguous flags and a mode whose solver has no beta prior."""
    if (isinstance(model.max_named_factors, (bool, np.bool_))
            or not isinstance(model.max_named_factors, (int, np.integer))
            or model.max_named_factors not in (1, 2)):
        raise ValueError(f'max_named_factors must be 1 or 2, got {model.max_named_factors!r}')
    vif = model.named_set_max_vif
    if vif is not None and (isinstance(vif, (bool, np.bool_))
                            or not isinstance(vif, (int, float, np.number))
                            or not np.isfinite(vif) or vif < 1):
        raise ValueError(f'named_set_max_vif must be finite and >= 1 or None, got {vif!r}')
    try:
        rule = BudgetRule(model.expert_prior_budget_rule)
    except (ValueError, TypeError):
        raise ValueError(f'unknown expert_prior_budget_rule {model.expert_prior_budget_rule!r}')
    if rule == BudgetRule.CLUSTER_MEAN:
        if not model.apply_ols_prior:
            raise ValueError('expert_prior_budget_rule=cluster_mean requires apply_ols_prior=True')
        if _mode_spec(model.model_type).grouping not in ('user', 'discovered'):
            raise ValueError(f'cluster_mean requires clusters, got model_type={model.model_type!r}')
    _validate_expert_bound_settings(
        model.expert_prior_bound_n_std, model.expert_prior_hac_lags,
        model.expert_prior_hac_lags_freq_dict, model.expert_prior_exposure_budget,
        model.expert_prior_bound_centre, model.expert_prior_bound_scope)
    if model.expert_prior_bound_n_std is not None:
        if not model.apply_ols_prior:
            raise ValueError('expert_prior_bound_n_std requires apply_ols_prior=True')
    if model.expert_prior_exposure_budget is not None:
        if not model.apply_ols_prior:
            raise ValueError('expert_prior_exposure_budget requires apply_ols_prior=True')
    if expert_bounds_enabled(model):
        if not _mode_spec(model.model_type).hard_constraints:
            raise ValueError('expert prior bounds require LASSO, group LASSO, HCGL or FCGL')
    _validate_prior_selection_type(model.prior_selection_type)
    if not isinstance(model.apply_ols_prior, (bool, np.bool_)):
        raise ValueError('apply_ols_prior must be a boolean')
    if model.factor_for_prior is not None:
        if not model.apply_ols_prior:
            raise ValueError('factor_for_prior requires apply_ols_prior=True')
        if not isinstance(model.factor_for_prior, (Mapping, pd.Series)):
            raise TypeError('factor_for_prior must be a mapping or pandas Series')
        if (isinstance(model.factor_for_prior, pd.Series)
                and not model.factor_for_prior.index.is_unique):
            raise ValueError('factor_for_prior response labels must be unique')
        for response, value in model.factor_for_prior.items():
            factors = _selected_prior_factors(value)
            if len(factors) > model.max_named_factors:
                raise ValueError(f'factor_for_prior[{response!r}] has {len(factors)} factors, '
                                 f'max_named_factors={model.max_named_factors}')
    if model.model_type == LassoModelType.UNILASSO:
        if model.apply_ols_prior:
            raise ValueError('apply_ols_prior is not supported by the UNILASSO solver')
        # The UniLasso solver takes no beta prior; reject rather than ignore it silently.
        if model.factors_beta_prior is not None:
            raise ValueError(
                'factors_beta_prior is not supported by the UNILASSO solver, '
                'which takes no beta prior'
            )


def validate_configuration(model) -> None:
    """Construction-time checks of every configuration parameter."""
    if not isinstance(model.model_type, LassoModelType):
        names = ", ".join(member.name for member in LassoModelType)
        raise ValueError(f"model_type must be a LassoModelType member ({names}), "
                         f"got {model.model_type!r}")
    validate_reg_lambda(model)
    validate_loss_mode(model)
    validate_ridge_mode(model)
    validate_ols_prior_mode(model)
    validate_sign_inputs_mode(model)
    validate_sign_method(model)
    if _mode_spec(model.model_type).grouping == "user" and model.group_data is None:
        raise ValueError(
            "group_data must be provided for model_type="
            f"{model.model_type.name}"
        )
    _validate_span(model.span)
    _validate_span(
        model.cluster_correlation_span, name="cluster_correlation_span"
    )
    if not (0.0 < model.cutoff_fraction <= 1.0):
        raise ValueError(
            f"cutoff_fraction must lie in (0, 1], "
            f"got {model.cutoff_fraction!r}"
        )
    if model.linkage_method not in VALID_LINKAGE_METHODS:
        raise ValueError(
            f"linkage_method must be one of {VALID_LINKAGE_METHODS}, "
            f"got {model.linkage_method!r}"
        )
    try:
        DistanceTransform(model.distance_transform)
    except ValueError:
        raise ValueError(
            f"distance_transform must be one of "
            f"{[t.value for t in DistanceTransform]}, "
            f"got {model.distance_transform!r}"
        ) from None
    try:
        ClusterCorrelationTransform(model.cluster_correlation_transform)
    except ValueError:
        raise ValueError(
            f"cluster_correlation_transform must be one of "
            f"{[item.value for item in ClusterCorrelationTransform]}, "
            f"got {model.cluster_correlation_transform!r}"
        ) from None
    try:
        DependenceMeasure(model.dependence_measure)
    except ValueError:
        raise ValueError(
            f"dependence_measure must be one of "
            f"{[m.value for m in DependenceMeasure]}, "
            f"got {model.dependence_measure!r}"
        ) from None
    if not 0.0 <= model.gerber_threshold <= 1.0:
        raise ValueError(
            f"gerber_threshold must lie in [0, 1], "
            f"got {model.gerber_threshold!r}"
        )
    if model.n_clusters is not None:
        if (not isinstance(model.n_clusters, (int, np.integer))
                or isinstance(model.n_clusters, bool)):
            raise ValueError(
                f"n_clusters must be an integer or None, "
                f"got {model.n_clusters!r}"
            )
        if model.n_clusters < 1:
            raise ValueError(
                f"n_clusters must be at least 1, got {model.n_clusters!r}"
            )
    try:
        smoother_type = ClusterSmootherType(model.cluster_smoother_type)
    except ValueError:
        raise ValueError(
            f"cluster_smoother_type must be one of "
            f"{list(ClusterSmootherType)}, got {model.cluster_smoother_type!r}"
        ) from None
    if model.smoother_delta < 0.0:
        raise ValueError(
            f"smoother_delta must be non-negative, got {model.smoother_delta!r}"
        )
    if not 0.0 <= model.smoother_lambda < 1.0:
        raise ValueError(
            f"smoother_lambda must lie in [0, 1), got {model.smoother_lambda!r}"
        )
    if smoother_type == ClusterSmootherType.HOLD and model.recluster_freq is None:
        raise ValueError(
            f"recluster_freq must be set for HOLD, got {model.recluster_freq!r}"
        )
    if smoother_type == ClusterSmootherType.NONE and model.recluster_freq is not None:
        raise ValueError(
            f"recluster_freq must be None when smoother is NONE, "
            f"got {model.recluster_freq!r}"
        )
    _validate_group_penalty(model.group_penalty)
    if not (0.0 <= model.l1_weight <= 1.0):
        raise ValueError(
            f"l1_weight must lie in [0, 1], got {model.l1_weight!r}"
        )


def validate_fit_modes(model) -> None:
    """Fit-time repeat of the mode checks; parameters may have changed since construction."""
    validate_loss_mode(model)
    validate_ridge_mode(model)
    validate_ols_prior_mode(model)
    validate_sign_inputs_mode(model)


def validate_sign_settings(model) -> None:
    """Fit-time checks of the automatic-sign span and variance settings."""
    validate_sign_method(model)
    _validate_span(model.auto_sign_ewma_span, name="auto_sign_ewma_span")
    try:
        SignVariance(model.auto_sign_variance)
    except (TypeError, ValueError):
        raise ValueError("auto_sign_variance must be 'date' or 'independent'") from None
    if model.auto_sign_use_fit_span and model.auto_sign_ewma_span is not None:
        raise ValueError("select either auto_sign_use_fit_span or auto_sign_ewma_span")


#: Canonical sign rules and their warning-free historical spellings.
SIGN_METHODS = tuple(item.value for item in AutoSignMethod)
LEGACY_SIGN_METHODS = {
    'sign_guided': AutoSignMethod.MULTI_FACTOR_SIGN_GUIDED.value,
    'conditional': AutoSignMethod.MULTI_FACTOR_SIGN_GUIDED.value,
    'ols_sign_guided': AutoSignMethod.SINGLE_FACTOR_SIGN_GUIDED.value,
    'marginal': AutoSignMethod.SINGLE_FACTOR_SIGN_GUIDED.value,
}


def resolve_sign_method(value: Union[AutoSignMethod, str]) -> str:
    """Return the canonical spelling of an ``auto_sign_method`` value.

    Historical spellings resolve to the same two rules. The constructor retains
    the supplied spelling, while fitted attributes record the canonical value.
    """
    if isinstance(value, str) and value in LEGACY_SIGN_METHODS:
        return LEGACY_SIGN_METHODS[value]
    if isinstance(value, str) and value in SIGN_METHODS:
        return AutoSignMethod(value).value
    raise ValueError(
        f"auto_sign_method must be one of {SIGN_METHODS} "
        f"(aliases {tuple(LEGACY_SIGN_METHODS)} are also accepted), got {value!r}"
    )


def validate_sign_method(model) -> None:
    """Validate opt-in evidence and failure policy without changing legacy settings."""
    resolve_sign_method(model.auto_sign_method)
    try:
        UnidentifiedPolicy(model.auto_sign_on_unidentified)
    except (TypeError, ValueError):
        raise ValueError("auto_sign_on_unidentified must be 'raise' or 'release'") from None


def validate_excluded_factors(model, x: pd.DataFrame) -> None:
    """``auto_sign_excluded_factors`` must name unique columns of ``x``."""
    excluded = model.auto_sign_excluded_factors
    if excluded is not None:
        if (isinstance(excluded, str)
                or not isinstance(excluded, (list, tuple))
                or any(not isinstance(name, str) for name in excluded)
                or len(set(excluded)) != len(excluded)):
            raise ValueError("auto_sign_excluded_factors must be unique factor names")
        missing = set(excluded) - set(x.columns)
        if missing:
            raise ValueError(
                f"auto_sign_excluded_factors not present in x: {sorted(missing)}"
            )


def validate_external_clusters(model_type, external_clusters, external_linkage,
                               external_cutoff) -> None:
    """External partitions are accepted only by the discovered-cluster group penalties."""
    if external_clusters is not None and not _mode_spec(model_type).external_clusters:
        raise ValueError(
            "external_clusters is supported only for HCGL and FCGL, "
            f"got model_type={model_type.name}"
        )
    if external_clusters is None and (
        external_linkage is not None or external_cutoff is not None
    ):
        raise ValueError("external linkage/cutoff metadata requires external_clusters")


def resolve_spans(model, span: Optional[float],
                  cluster_correlation_span: Optional[float]) -> Tuple[Optional[float],
                                                                      Optional[float]]:
    """Effective beta and clustering spans of one fit, validated.

    An explicit ``None`` check gives precedence to the per-call value: ``span or
    model.span`` would treat ``span=0`` as unset. A missing clustering span falls back to
    the model's clustering span and then to the effective beta span.
    """
    eff_span = model.span if span is None else span
    _validate_span(eff_span)
    configured_cluster_span = (
        model.cluster_correlation_span
        if cluster_correlation_span is None
        else cluster_correlation_span
    )
    eff_cluster_correlation_span = (
        eff_span if configured_cluster_span is None else configured_cluster_span
    )
    _validate_span(
        eff_cluster_correlation_span, name="cluster_correlation_span"
    )
    return eff_span, eff_cluster_correlation_span


def _require_labels(name: str, axis: str, required: pd.Index, available: pd.Index) -> None:
    """Report absent labels in panel order, allowing extra labels and a different order."""
    missing = required.difference(available, sort=False)
    if len(missing):
        raise ValueError(f"{name} is missing {len(missing)} {axis} labels, "
                         f"including {missing[:5].tolist()!r}")


def validate_labelled_settings(model: object, x: pd.DataFrame, y: pd.DataFrame) -> None:
    """Check only the settings selected by the mode and response count."""
    spec = _mode_spec(model.model_type)
    if spec.grouping == "user" and not (spec.single_response_lasso and y.shape[1] == 1):
        groups = model.group_data
        if not isinstance(groups, pd.Series):
            raise TypeError(f"group_data must be a pandas Series, got {type(groups).__name__}. "
                            "Use pd.Series(groups, index=y.columns) with response labels "
                            "(y0, y1, ... for arrays).")
        _require_labels("group_data", "response", y.columns, groups.index)

    for name, used in (
        ("factors_beta_loading_signs", spec.hard_constraints),
        ("factors_beta_prior", spec.solver in ("lasso", "group", "cooperative")),
    ):
        frame = getattr(model, name)
        if not used or frame is None:
            continue
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame, got {type(frame).__name__}. "
                            "Use pd.DataFrame(values, index=y.columns, columns=x.columns) "
                            "with response rows and factor columns (y0, y1, ... and "
                            "x0, x1, ... for arrays).")
        _require_labels(name, "response", y.columns, frame.index)
        _require_labels(name, "factor", x.columns, frame.columns)


def coerce_fit_inputs(
    x: Union[pd.DataFrame, pd.Series, np.ndarray],
    y: Union[pd.DataFrame, pd.Series, np.ndarray],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Coerce Series/ndarray → DataFrame and validate shapes / index alignment.

    NumPy arrays are accepted for \\pkg{scikit-learn} interoperability
    (``Pipeline``, ``GridSearchCV``, ``cross_val_score`` pass ndarrays):
    a 1-D array becomes a single-column frame, a 2-D array gets generated
    ``x0, x1, ...`` / ``y0, y1, ...`` column names and a shared
    ``RangeIndex``. DataFrame inputs are unchanged, so existing callers
    and the named-index behaviour the rest of the pipeline relies on are
    unaffected.

    When ``x`` and ``y`` have the same length but different indexes, an input
    with the unlabelled default index ``0..n-1`` (an ndarray, or an unlabelled
    Series or frame) takes the other input's labels. Two labelled inputs with
    different labels raise ``ValueError``: before 0.25 ``y`` was silently
    relabelled with ``x``'s index, which paired rows by position.
    """
    if isinstance(x, np.ndarray):
        # A 1-D array of length T is one regressor observed T times —
        # mirror the y handling and the pd.Series-x convention. The
        # previous ``np.atleast_2d`` turned shape (T,) into a (1, T)
        # row (one observation, T features) and fit() then failed on
        # index alignment with a misleading error message.
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        x = pd.DataFrame(
            x, columns=[f"x{j}" for j in range(x.shape[1])]
        )
    if isinstance(y, np.ndarray):
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        y = pd.DataFrame(
            y, columns=[f"y{k}" for k in range(y.shape[1])]
        )
    if isinstance(x, pd.Series):
        x = x.to_frame()
    if isinstance(y, pd.Series):
        y = y.to_frame()
    if not isinstance(x, pd.DataFrame):
        raise TypeError(
            f"x must be pd.DataFrame, pd.Series, or np.ndarray, "
            f"got {type(x).__name__}"
        )
    if not isinstance(y, pd.DataFrame):
        raise TypeError(
            f"y must be pd.DataFrame, pd.Series, or np.ndarray, "
            f"got {type(y).__name__}"
        )
    if len(x) == 0:
        raise ValueError("Empty input: x and y must have at least one row")
    # ndarray inputs (and unlabelled Series/frames) carry the default RangeIndex
    # 0..n-1. An unlabelled side adopts the other side's labels; two labelled
    # inputs with different labels are refused rather than silently realigned.
    if len(x) == len(y) and not x.index.equals(y.index):
        if _is_default_index(y.index):
            y = y.set_axis(x.index, axis=0)
        elif _is_default_index(x.index):
            x = x.set_axis(y.index, axis=0)
        else:
            raise ValueError(
                f"x and y have {len(x)} rows each but different index labels; "
                f"align them explicitly (for example y.reindex(x.index)) before fitting"
            )
    if not x.index.equals(y.index):
        raise ValueError(
            f"x and y must share the same index: "
            f"x has {len(x)} rows, y has {len(y)} rows"
        )
    return x, y


def coerce_prediction_input(
    values: Union[pd.DataFrame, pd.Series, np.ndarray], columns: pd.Index,
) -> pd.DataFrame:
    """Preserve labelled inputs and give arrays the fitted column order."""
    if isinstance(values, np.ndarray):
        if values.ndim == 1:
            values = values[:, None] if len(columns) == 1 else values[None, :]
        return pd.DataFrame(values, columns=columns)
    return values.to_frame() if isinstance(values, pd.Series) else values


def coerce_score_inputs(
    x: Union[pd.DataFrame, pd.Series, np.ndarray],
    y: Union[pd.DataFrame, pd.Series, np.ndarray],
    coef: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply fitted labels to array inputs and share the observation index for mixed inputs."""
    if isinstance(x, pd.DataFrame) and isinstance(y, pd.DataFrame):
        return x, y
    return coerce_fit_inputs(
        coerce_prediction_input(x, coef.columns), coerce_prediction_input(y, coef.index),
    )


def _is_default_index(index: pd.Index) -> bool:
    """Whether ``index`` is the unlabelled default ``RangeIndex(0, n)``."""
    return isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1
