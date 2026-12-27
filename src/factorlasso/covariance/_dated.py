"""Point-in-time delivery of labelled factor moments.

Centred estimates use observed log changes and a separate weight mass for
each factor. Raw estimates retain the zero seed and pairwise carry.
A covariance horizon is a linear conversion of return units.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral

import numpy as np
import pandas as pd

from factorlasso.utils._covariance_export import _digest, _observations, _release
from factorlasso.utils._ewm import _ewm_covariance_path, compute_ewm_covar


def _timestamp(value, name):
    date = pd.Timestamp(value)
    if pd.isna(date) or date.tz is not None:
        raise ValueError(f"{name} needs a known unzoned timestamp")
    return date


def _frequency(freq):
    offset = pd.tseries.frequencies.to_offset(freq)
    for cls, count in (
        (pd.offsets.BusinessDay, 252), (pd.offsets.Day, 365), (pd.offsets.Week, 52),
        (pd.offsets.MonthEnd, 12), (pd.offsets.BusinessMonthEnd, 12),
        (pd.offsets.QuarterEnd, 4), (pd.offsets.BQuarterEnd, 4),
        (pd.offsets.YearEnd, 1), (pd.offsets.BYearEnd, 1),
    ):
        if isinstance(offset, cls) and offset.n > 0:
            return count / offset.n
    raise ValueError(f"unsupported closing frequency {freq!r}")


@dataclass(frozen=True)
class CovarianceRequest:
    """Inclusive dated estimation contract for log-return levels or asset scenarios.

    Parameters
    ----------
    cutoff, available_through : pandas.Timestamp
        Decision limit and last admissible data timestamp in the same unzoned calendar.
    factor_order, asset_order : tuple
        Unique ordered labels. Asset order is required for total risk.
    window_start : pandas.Timestamp, optional
        First eligible input, including the initial price anchor.
    return_frequency, review_frequency : str
        Pandas observation and review offsets. Span counts return observations.
    span : float
        EWMA span. The default is 60 monthly returns.
    min_periods : int
        Minimum observed pair count. Centred estimates require at least two.
    demean : bool
        Centre on the weighted means at the review date and correct for
        estimating them. This requires a span greater than one.
    units : str
        Quarterly or annual covariance units.
    currency, model_id, scenario, convention : str
        Caller-declared basis, approved model identifier, case and log-return convention.
    max_close_age_days : int, optional
        Maximum calendar days between an observed level and its period label.
    """

    cutoff: pd.Timestamp
    available_through: pd.Timestamp
    factor_order: tuple
    asset_order: tuple = ()
    window_start: pd.Timestamp | None = None
    return_frequency: str = "ME"
    review_frequency: str = "QE"
    span: float = 60
    min_periods: int = 1
    demean: bool = True
    units: str = "quarterly"
    currency: str = "unspecified"
    model_id: str = "ewma"
    scenario: str = "base"
    convention: str = "log excess"
    max_close_age_days: int | None = None

    def __post_init__(self):
        for name in ("cutoff", "available_through", "window_start"):
            if name != "window_start" or self.window_start is not None:
                object.__setattr__(self, name, _timestamp(getattr(self, name), name))
        if self.available_through > self.cutoff or (
                self.window_start is not None and self.window_start > self.available_through):
            raise ValueError("invalid input window or future availability")
        for name in ("factor_order", "asset_order"):
            labels = tuple(getattr(self, name))
            if not pd.Index(labels).is_unique or pd.Index(labels).hasnans:
                raise ValueError(f"expected unique labels for {name}")
            object.__setattr__(self, name, labels)
        if self.min_periods is None:
            raise ValueError("missing minimum observations")
        if not self.factor_order or self.units not in ("quarterly", "annual"):
            raise ValueError("expected ordered factors and quarterly or annual units")
        if not all(isinstance(x, str) and x.strip() for x in
                   (self.currency, self.model_id, self.scenario)):
            raise ValueError("missing currency, model identifier or scenario")
        if self.convention not in ("log excess", "log total"):
            raise ValueError("expected log excess or log total convention")
        if isinstance(self.span, bool) or not np.isfinite(self.span) or self.span < 1 or (
                not isinstance(self.demean, bool)):
            raise ValueError("invalid EWMA span or demean setting")
        for value, lower in ((self.min_periods, 1), (self.max_close_age_days, 0)):
            if value is not None and (not isinstance(value, Integral) or isinstance(value, bool)
                                      or value < lower):
                raise ValueError("invalid minimum observations or maximum age")
        if self.demean:
            if self.span <= 1:
                raise ValueError("demeaned covariance requires span > 1")
            object.__setattr__(self, "min_periods", max(2, self.min_periods))
        _frequency(self.return_frequency)
        _frequency(self.review_frequency)


@dataclass(frozen=True)
class CovariancePath:
    """Dated matrices and diagnostics, including scheduled dates withheld for burn-in."""

    request: CovarianceRequest
    matrices: dict[pd.Timestamp, pd.DataFrame]
    diagnostics: dict[pd.Timestamp, dict]


def _settings(spec):
    return dict(model_id=spec.model_id, currency=spec.currency, scenario=spec.scenario,
                frequency=spec.return_frequency, review_frequency=spec.review_frequency,
                convention=spec.convention, units=spec.units, factor_order=list(spec.factor_order))


def estimate_sample_covariance(returns: pd.DataFrame, *, periods_per_year: float = 1.,
                               units: str = "native") -> pd.DataFrame:
    """Compute a descriptive, complete-case sample covariance with denominator n minus one.

    Parameters
    ----------
    returns : pandas.DataFrame
        Ordered, complete returns after any model warm-up, including single columns.
    periods_per_year : float
        Return observations per year. Required for conversion to annual units.
    units : str
        Either native or annual.

    Returns
    -------
    pandas.DataFrame
        Full-sample descriptive moment with labelled axes. Never a rolling backfill.
    """
    if (not isinstance(returns, pd.DataFrame) or returns.empty or len(returns) < 2
            or not returns.columns.is_unique or not np.isfinite(returns.to_numpy()).all()
            or units not in ("native", "annual") or not np.isfinite(periods_per_year)
            or periods_per_year <= 0):
        raise ValueError("sample covariance needs complete labelled returns and known units")
    scale = periods_per_year if units == "annual" else 1.
    values = np.atleast_2d(np.cov(returns.to_numpy().T, ddof=1)) * scale
    return _release(values, returns.columns, units=units, periods_per_year=periods_per_year,
                    coverage=[len(returns)] * returns.shape[1], model_id="sample_ddof1",
                    input_id=_digest(returns), descriptive=True, **_observations(returns.index))


def _window(data, spec):
    index = data.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is not None or index.hasnans
            or not index.is_unique or not index.is_monotonic_increasing or data.empty):
        raise ValueError("expected nonempty ascending unique unzoned observation dates")
    return data.loc[spec.window_start:spec.available_through]


def _closes(levels, spec, received_at):
    data = _window(levels, spec)
    if data.empty:
        return data, pd.Series(dtype="datetime64[ns]")
    # Pandas' default business-day bins attach the weekend to the preceding Friday.
    # Map observations to the first close at or after the actual timestamp instead.
    grid = pd.date_range(data.index[0].normalize(), spec.available_through,
                         freq=spec.return_frequency)
    positions = grid.searchsorted(data.index, side="left")
    eligible = positions < len(grid)
    if received_at is not None:
        if not received_at.index.equals(levels.index):
            raise ValueError("receipt dates must align exactly with input observations")
        releases = pd.to_datetime(received_at.loc[data.index])
        if releases.isna().any() or releases.dt.tz is not None:
            raise ValueError("expected known unzoned receipt dates")
        # A release after its own close cannot restate that close or enter a later bin.
        eligible[eligible] = releases[eligible] <= grid[positions[eligible]]
    if not eligible.any():
        return data.iloc[:0], pd.Series(dtype="datetime64[ns]")
    observed = data.index[eligible]
    ends = grid[positions[eligible]]
    grid = grid[grid >= ends[0]]
    dates = pd.Series(observed, index=ends).groupby(level=0).last().reindex(grid)
    closes = data.reindex(pd.DatetimeIndex(dates)).set_axis(grid).astype(float)
    if spec.max_close_age_days is not None:
        stale = (grid.to_series() - dates).dt.days > spec.max_close_age_days
        closes.loc[stale] = np.nan
    return closes.where(np.isfinite(closes) & (closes > 0)), dates


def estimate_rolling_factor_covariance(levels: pd.DataFrame, request: CovarianceRequest, *,
                                       received_at: pd.Series | None = None) -> CovariancePath:
    """Estimate a causal EWMA path from positive log-return index levels.

    Parameters
    ----------
    levels : pandas.DataFrame
        Dated factor levels in requested order. Invalid closes leave both returns missing.
    request : CovarianceRequest
        Sample the state at the first return close on or after each scheduled review.
    received_at : pandas.Series, optional
        Receipt time per observation. Exclude rows unavailable at their close.

    Returns
    -------
    CovariancePath
        Labelled estimates with prefix fingerprints and observed pair counts. Empty or
        immature histories never receive a fabricated matrix. The centred
        path uses the same marginal divisors and common-row cross products
        as ``compute_ewm_covar(..., mean_adj_type="ewma")``. The raw path
        estimates second moments about zero with pairwise carry.
    """
    spec = request
    if levels.attrs.get("currency", spec.currency) != spec.currency:
        raise ValueError("factor levels and request have different currency")
    if levels.attrs.get("convention", spec.convention) != spec.convention:
        raise ValueError("factor levels and request have different return conventions")
    if tuple(levels.columns) != spec.factor_order:
        raise ValueError("factor order differs from request")
    prices, dates = _closes(levels, spec, received_at)
    matrices, diagnostics = {}, {}
    path = CovariancePath(spec, matrices, diagnostics)
    if len(prices) < 2:
        return path
    changes = np.log(prices).diff().iloc[1:]
    values = changes.to_numpy()
    schedule = pd.date_range(changes.index[0], changes.index[-1], freq=spec.review_frequency)
    positions = np.unique(changes.index.searchsorted(schedule, side="left"))
    scale = _frequency(spec.return_frequency) / (4 if spec.units == "quarterly" else 1)
    if spec.demean:
        centred = _ewm_covariance_path(values, 1.0 - 2.0 / (spec.span + 1.0), positions)
    state = None
    start = 0
    overlap = np.zeros((len(levels.columns),) * 2, dtype=np.int64)
    prefix = sha256()
    observed = dates.where(prices.notna().any(axis=1)).ffill()
    for pos in positions:
        stop = int(pos) + 1
        date = changes.index[pos]
        valid = np.isfinite(values[start:stop]).astype(np.int64)
        overlap += valid.T @ valid
        if spec.demean:
            state = next(centred)
        else:
            state = compute_ewm_covar(values[start:stop], span=spec.span, covar0=state)
        first = start + 1 if start else 0
        prefix.update(_digest(prices.iloc[first:stop + 1], dates.iloc[first:stop + 1]).encode())
        start = stop
        last = observed.iloc[stop]
        info = dict(**_settings(spec), span=float(spec.span), demean=spec.demean,
                    scale=scale, min_periods=int(spec.min_periods),
                    max_close_age_days=spec.max_close_age_days, missing_policy="pairwise_ffill",
                    as_of=date.isoformat(), available_through=date.isoformat(),
                    last_observation=None if pd.isna(last) else last.isoformat(),
                    window_start=prices.index[0].isoformat(), input_rows=stop + 1,
                    input_id=prefix.hexdigest(), coverage=overlap.diagonal().tolist(),
                    overlap=overlap.tolist())
        if spec.demean:
            info.update(variance_convention="ewma_unbiased",
                        missing_policy="observed_marginals_joint_products")
        if overlap.min() < spec.min_periods:
            diagnostics[date] = dict(**info, status="burn_in", validated=False)
            continue
        matrix = _release(state * scale, levels.columns, **info)
        matrices[date] = matrix
        diagnostics[date] = matrix.attrs.copy()
    return path
