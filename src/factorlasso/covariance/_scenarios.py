"""Dated, labelled factor-risk scenarios using the existing assembly and correlation kernels.

The optional retention rule fits one constrained coefficient on a trailing holdout.
It targets off-diagonal correlation error, with no claim of optimal portfolio risk.
The adverse innovation is a deterministic sensitivity in native residual units.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from factorlasso.covariance._dated import CovarianceRequest, _settings, _timestamp, _window
from factorlasso.utils._covariance_export import _checked, _digest, _matrix_sha256, _release
from factorlasso.covariance._factor_covar import CurrentFactorCovarData, ResidualType
from factorlasso.covariance._residual_correlation import (
    _prepare_common_residuals, estimate_residual_correlation,
)


def _retention(common, frequency, periods, span, policy):
    split = len(common) * 3 // 4
    if split < 4 or len(common) - split < 3 or common.isna().any().any():
        raise ValueError("calibration needs at least three complete holdout rows and four training")
    meta = pd.DataFrame(dict(frequency=frequency, beta_span=span,
                             annualisation_factor=periods, residual_scale=1.), index=common.columns)
    train = common.iloc[:split]
    fit = estimate_residual_correlation(train, meta, train.index[-1], missing_policy=policy)
    target = common.iloc[split:].corr().to_numpy()
    upper = np.triu_indices(len(meta), 1)
    x = fit.correlation.to_numpy()[upper]
    y = target[upper]
    if not np.isfinite(y).all() or not x @ x > 0:
        raise ValueError("retention unidentified on the calibration sample")
    return float(np.clip((x @ y) / (x @ x), 0., 1.))


def _eligible(frame, spec):
    attrs = frame.attrs
    if "validated" in attrs and (not isinstance(attrs["validated"], (bool, np.bool_))
                                 or not attrs["validated"]):
        raise ValueError("rejected upstream estimate")
    if attrs.get("status", "ready") not in ("ready", "ok", "valid", "validated", "success"):
        raise ValueError("upstream estimate unavailable")
    date = _timestamp(attrs.get("as_of", spec.available_through), "as_of")
    through = _timestamp(attrs.get("available_through", date), "available_through")
    last = _timestamp(attrs.get("last_observation", through), "last_observation")
    if not last <= through <= date <= spec.available_through:
        raise ValueError("future upstream estimate or observation")
    if attrs.get("currency", spec.currency) != spec.currency:
        raise ValueError("unmatched currency")
    return last


def estimate_covariance_scenarios(
    factor_covariance: pd.DataFrame, loadings: pd.DataFrame, request: CovarianceRequest, *,
    residual_variance: pd.Series | None = None, residuals: pd.DataFrame | None = None,
    metadata: pd.DataFrame | None = None, holdings: pd.DataFrame | None = None,
    retention: float | str = .5, shock: float = -2., missing_policy: str = "pairwise_ffill",
    factor_units: str = "annual",
) -> dict[str, pd.DataFrame]:
    """Request annual total, systematic and residual-dependence scenarios.

    Parameters
    ----------
    factor_covariance, loadings : pandas.DataFrame
        Ordered factor matrix and assets by factors. Supplied dates must be available.
    request : CovarianceRequest
        Annual units, factor and asset labels and inclusive time bounds.
    residual_variance : pandas.Series, optional
        Annual variance in asset order. If omitted use native sample variances after
        undoing residual multipliers, with each asset's own annualisation factor.
    residuals, metadata : pandas.DataFrame, optional
        Native log residuals and the metadata of estimate_residual_correlation.
        Omitting both explicitly requests only diagonal and systematic cases.
    holdings : pandas.DataFrame, optional
        Asset by sleeve weights. Each column sums to one. Return sleeves alone.
    retention : float or "auto"
        Empirical correlation weight for the shrunk case. Auto fits on a trailing
        quarter of the common history and requires complete overlap.
    shock : float
        Common signed shock in native standard deviations on the final observation.
    missing_policy : str
        Pairwise carry or the separate zero_innovation sensitivity.
    factor_units : str
        Annual or quarterly input. Residual variance is always annual.

    Returns
    -------
    dict
        Validated labelled matrices keyed by scenario, with diagnostics in attrs.
        No fallback to another scenario on rejection.
    """
    spec = request
    factors, assets = pd.Index(spec.factor_order), pd.Index(spec.asset_order)
    if (spec.units != "annual" or assets.empty or not loadings.index.equals(assets)
            or not loadings.columns.equals(factors) or not factor_covariance.index.equals(factors)
            or not factor_covariance.columns.equals(factors)):
        raise ValueError("annual scenario requires the requested asset and factor order")
    if (factor_units not in ("quarterly", "annual")
            or factor_covariance.attrs.get("units", factor_units) != factor_units):
        raise ValueError("inconsistent factor covariance units")
    if not np.isfinite(loadings.to_numpy()).all() or not np.isfinite(shock):
        raise ValueError("expected finite loadings and shock")
    if retention != "auto" and (not np.isfinite(retention) or not 0 <= retention <= 1):
        raise ValueError("retention must be in [0, 1] or auto")
    if missing_policy not in ("pairwise_ffill", "zero_innovation"):
        raise ValueError("unknown missing policy")
    scale = 4 if factor_units == "quarterly" else 1
    factor = factor_covariance * scale
    _checked(factor, factors)
    last = _eligible(factor_covariance, spec)
    attrs = factor_covariance.attrs
    if "matrix_sha256" in attrs and attrs["matrix_sha256"] != _matrix_sha256(factor_covariance):
        raise ValueError("factor covariance fingerprint mismatch")
    if attrs.get("convention", spec.convention) != spec.convention:
        raise ValueError("unmatched factor return convention")
    if "order" in attrs and list(attrs["order"]) != list(factors):
        raise ValueError("unmatched factor covariance order")
    _eligible(loadings, spec)
    labels = loadings.index
    if holdings is not None:
        _eligible(holdings, spec)
        if (not holdings.index.equals(assets) or not holdings.columns.is_unique or holdings.empty
                or not np.isfinite(holdings.to_numpy()).all()
                or not np.allclose(holdings.sum(), 1., rtol=0., atol=1e-10)):
            raise ValueError("expected aligned, fully invested sleeve holdings")
        labels = holdings.columns
    if (metadata is None) != (residuals is None):
        raise ValueError("supply both native residuals and metadata")
    details = _settings(spec)
    details.update(asset_order=list(assets), as_of=spec.cutoff.isoformat(), scale=scale,
                   available_through=spec.available_through.isoformat(),
                   factor_units=factor_units, last_observation=last.isoformat(),
                   variance_source="native_sample" if residual_variance is None else "supplied")
    history = None
    if residuals is not None:
        if (not residuals.columns.equals(assets) or not metadata.index.equals(assets)
                or not metadata.columns.is_unique):
            raise ValueError("expected matching residual and metadata order")
        _eligible(residuals, spec)
        _eligible(metadata, spec)
        history = _window(residuals, spec)
        if np.isinf(history.to_numpy()).any():
            raise ValueError("infinite residual")
        common, meta, freq, span, periods, _ = _prepare_common_residuals(
            history, metadata, spec.available_through, None, None, None)
        mask = common.notna().to_numpy(dtype=np.int64)
        counts = mask.T @ mask
        if counts.min() < spec.min_periods and missing_policy != "zero_innovation":
            raise ValueError(f"insufficient common residual overlap: {counts.tolist()}")
        if counts.diagonal().min() < spec.min_periods:
            raise ValueError("insufficient marginal residual history")
        native = history.div(meta.residual_scale, axis=1)
        if residual_variance is None:
            residual_variance = native.var(ddof=1) * meta.annualisation_factor
        details.update(residual_through=common.index[-1].isoformat(), residual_frequency=freq,
                       beta_span=span, window_start=history.index[0].isoformat(),
                       missing_policy=missing_policy, overlap=counts.tolist(),
                       coverage=counts.diagonal().tolist(), min_periods=spec.min_periods,
                       last_observation=max(last, common.index[-1]).isoformat())
    if (residual_variance is None or not residual_variance.index.equals(assets)
            or not np.isfinite(residual_variance).all() or (residual_variance < 0).any()
            or residual_variance.attrs.get("units", "annual") != "annual"):
        raise ValueError("expected annual nonnegative residual variance in asset order")
    _eligible(residual_variance, spec)
    variance = residual_variance.to_frame("residual_var")
    common_id = _digest(factor_covariance, loadings, variance, holdings, history, metadata,
                        factor_covariance.attrs.get("result_id"))
    result = {}

    def emit(name, frame, **settings):
        if holdings is not None:
            frame = holdings.T @ frame @ holdings
        result[name] = _release(frame, labels, **dict(details, scenario=name),
                                input_id=_digest(common_id, settings), **settings)

    base = CurrentFactorCovarData(factor, loadings, variance, estimation_date=spec.cutoff)
    emit("diagonal", base.get_y_covar(residual_type=ResidualType.ORTHOGONAL))
    emit("systematic", base.get_y_covar(residual_var_weight=0.))
    if history is None:
        return result

    def fitted(data):
        corr = estimate_residual_correlation(data, metadata, spec.available_through,
                                             missing_policy=missing_policy)
        return CurrentFactorCovarData(factor, loadings, variance, estimation_date=spec.cutoff,
                                      residual_correlation=corr)

    current = fitted(history)
    calibrated = retention == "auto"
    rho = (_retention(common, freq, periods, span, missing_policy) if calibrated
           else float(retention))
    emit("empirical", current.get_y_covar(residual_type=ResidualType.EMPIRICAL), retention=1.)
    emit("shrunk", current.get_y_covar(residual_type=ResidualType.SHRINKAGE,
                                       residual_shrinkage=1. - rho),
         retention=rho, calibrated=calibrated)
    stressed = history.copy()
    innovation = shock * np.sqrt(residual_variance / meta.annualisation_factor)
    # Stress observed assets only. Never manufacture overlap across missing releases.
    date = history.dropna(how="all").index[-1]
    stressed.loc[date] = (innovation * meta.residual_scale).where(history.loc[date].notna())
    emit("adverse", fitted(stressed).get_y_covar(residual_type=ResidualType.EMPIRICAL),
         retention=1., shock=float(shock))
    return result
