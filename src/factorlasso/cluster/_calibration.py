"""Noise-floor calibration of the partition bonus for rolling clusters.

The partition bonus of :func:`~factorlasso.apply_partition_distance_bonus` subtracts a
threshold ``delta`` from the distance ``d_ij = 1 - rho_ij`` of every pair that shared a cluster
at the previous date. This module sets ``delta`` at the sampling noise of the correlation
estimate instead of tuning it::

    delta_level      = z * sqrt(1 + kappa) * (1 - rho_bar**2) / sqrt(N)
    delta_innovation = sqrt(2 * (1 - lam**k)) * delta_level,    lam = 1 - 2 / (N + 1)

``N`` is the EWMA span of the clustering correlation, ``kappa`` the kurtosis parameter of an
elliptical law (one third of the excess kurtosis, zero for Gaussian returns), ``rho_bar`` a
representative within-cluster correlation, ``z`` the Gaussian quantile of the tolerated
false-flip rate and ``k`` the number of observation periods between estimation dates. The level
form is the stationary standard error of an EWMA correlation. The innovation form is the
standard error of its change over ``k`` periods.

Conventions. ``kappa_hat = max(0, median_i(g_i) / 3)``, where ``g_i`` is the unbiased sample
excess kurtosis of response ``i`` between the first and the last estimation date. ``rho_bar`` is
the median of the within-cluster pairwise correlations pooled over the unsmoothed partitions of
all estimation dates, read from the EWMA Pearson correlations the clustering uses. Every input
is a function of observations no later than the last estimation date, so a call with the dates
up to ``t`` is point in time at ``t``.

Entry points: :class:`PartitionBonusCalibration` holds the inputs and evaluates both thresholds,
and :func:`calibrate_partition_bonus` estimates the inputs from a response panel. Applying the
bonus belongs to ``_smoothing``, and the choice of ``z`` belongs to the caller.

References
----------
Neudecker, H., and Wesselman, A. M. (1990). The asymptotic variance matrix of the sample
correlation matrix. *Linear Algebra and its Applications* 127, 589-599.
DOI 10.1016/0024-3795(90)90363-H.

The standard error ``sqrt(1 + kappa) * (1 - rho**2) / sqrt(n)`` of a correlation coefficient
under an elliptical law follows from the asymptotic variance in that source by the delta method.
The adaptation here does NOT inherit its sampling frame. The EWMA span replaces the sample size:
an EWMA of independent terms with decay ``lam`` has the variance of one term divided by ``N``.
One ``rho_bar`` stands in for every pair, ``kappa_hat`` is a cross-sectional median of marginal
kurtoses and not a multivariate estimate, and serial dependence in volatility is not modelled.
The thresholds are derived for Pearson correlation and the ``1 - rho`` distance only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np
import pandas as pd

from factorlasso.cluster._dependence import DependenceMeasure
from factorlasso.cluster._hierarchical import ClusterCorrelationTransform, DistanceTransform
from factorlasso.cluster._response import _ResponseDependenceSettings
from factorlasso.cluster._smoothing import (
    ClusterSmootherType,
    _effective_cluster_correlation_span,
    _iter_correlation_inputs,
    compute_rolling_smoothed_clusters,
)


@dataclass(frozen=True)
class PartitionBonusCalibration:
    """Inputs of the noise-floor calibration and the two thresholds they imply.

    Parameters
    ----------
    span : float
        EWMA span ``N`` of the clustering correlation, in observation periods.
    kappa_hat : float
        Kurtosis parameter of an elliptical law: one third of the excess kurtosis.
    rho_bar : float
        Representative within-cluster correlation.
    z : float
        Gaussian quantile ``z_{1-alpha}`` of the tolerated false-flip rate. The default of one
        corresponds to a one-sided rate of about 16%.
    step : float, optional
        Observation periods ``k`` between consecutive estimation dates. Only
        ``delta_innovation`` needs it.
    pair_observations : int, optional
        Within-cluster pairs pooled into ``rho_bar``.
    dates_used : int, optional
        Estimation dates that contributed at least one pair.
    """

    span: float
    kappa_hat: float
    rho_bar: float
    z: float = 1.0
    step: Optional[float] = None
    pair_observations: Optional[int] = None
    dates_used: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate the calibration inputs."""
        if not np.isfinite(self.span) or self.span <= 0.0:
            raise ValueError(f"span must be positive and finite, got {self.span!r}")
        if not np.isfinite(self.kappa_hat) or self.kappa_hat < 0.0:
            raise ValueError(
                f"kappa_hat must be non-negative and finite, got {self.kappa_hat!r}"
            )
        if not np.isfinite(self.rho_bar) or abs(self.rho_bar) > 1.0:
            raise ValueError(f"rho_bar must lie in [-1, 1], got {self.rho_bar!r}")
        if not np.isfinite(self.z) or self.z <= 0.0:
            raise ValueError(f"z must be positive and finite, got {self.z!r}")
        if self.step is not None and (not np.isfinite(self.step) or self.step <= 0.0):
            raise ValueError(f"step must be positive and finite or None, got {self.step!r}")

    @property
    def delta_level(self) -> float:
        """Level threshold ``z * sqrt(1 + kappa) * (1 - rho_bar**2) / sqrt(N)``."""
        return float(
            self.z * np.sqrt(1.0 + self.kappa_hat) * (1.0 - self.rho_bar ** 2)
            / np.sqrt(self.span)
        )

    @property
    def delta_innovation(self) -> Optional[float]:
        """Innovation threshold ``sqrt(2 * (1 - lam**k)) * delta_level``, or None without step."""
        if self.step is None:
            return None
        decay = 1.0 - 2.0 / (self.span + 1.0)
        return float(self.delta_level * np.sqrt(2.0 * (1.0 - decay ** self.step)))


def calibrate_partition_bonus(
    y: pd.DataFrame,
    estimation_dates: List[pd.Timestamp],
    lasso_model: Any,
    eligibility: Optional[pd.DataFrame] = None,
    *,
    z: float = 1.0,
    step: Optional[float] = None,
) -> PartitionBonusCalibration:
    """Estimate the noise-floor partition bonus from response-return history.

    The unsmoothed partitions of ``estimation_dates`` are computed first, with the model's
    clustering settings and ``ClusterSmootherType.NONE``. Their within-cluster correlations give
    ``rho_bar`` and the responses they contain give ``kappa_hat``. The configured smoother and
    ``smoother_delta`` of ``lasso_model`` do not enter.

    Parameters
    ----------
    y : pandas.DataFrame
        Response returns at the estimation frequency. Observations after the last estimation
        date are not used.
    estimation_dates : list of pandas.Timestamp
        Estimation dates of the baseline partitions. They are sorted internally.
    lasso_model : LassoModel
        Declarative clustering configuration. The model is not fitted or mutated. It must use
        Pearson dependence, the ``1 - rho`` distance, no common-mode transform and an EWMA span.
        The annotation is ``Any`` because ``cluster`` does not import ``linear_model``.
    eligibility : pandas.DataFrame, optional
        Point-in-time Boolean eligibility, as in :func:`compute_rolling_smoothed_clusters`.
    z : float
        Gaussian quantile ``z_{1-alpha}`` of the tolerated false-flip rate.
    step : float, optional
        Observation periods ``k`` between consecutive estimation dates, for the innovation
        threshold.

    Returns
    -------
    PartitionBonusCalibration
        The estimated inputs, with ``delta_level`` and ``delta_innovation``.

    Raises
    ------
    ValueError
        If the dates are empty, the model has no span or uses a dependence measure, distance or
        correlation transform the calibration is not derived for, no baseline cluster holds two
        responses, or no response has the four observations a kurtosis estimate needs.
    """
    dates = [pd.Timestamp(date) for date in sorted(estimation_dates)]
    if not dates:
        raise ValueError("estimation_dates must not be empty")
    span = _effective_cluster_correlation_span(lasso_model)
    if span is None:
        raise ValueError(
            "the calibration needs an EWMA span; cluster_correlation_span and span are None"
        )
    measure = DependenceMeasure(lasso_model.dependence_measure)
    if measure != DependenceMeasure.PEARSON:
        raise ValueError(f"the calibration is derived for Pearson dependence, got {measure!r}")
    distance = DistanceTransform(lasso_model.distance_transform)
    if distance != DistanceTransform.ONE_MINUS_RHO:
        raise ValueError(f"the calibration is derived for the 1 - rho distance, got {distance!r}")
    transform = ClusterCorrelationTransform(lasso_model.cluster_correlation_transform)
    if transform != ClusterCorrelationTransform.NONE:
        raise ValueError(
            f"the calibration is derived for untransformed correlations, got {transform!r}"
        )

    baseline_model = lasso_model.copy(
        kwargs={"cluster_smoother_type": ClusterSmootherType.NONE, "recluster_freq": None}
    )
    baseline = compute_rolling_smoothed_clusters(
        y, dates, baseline_model, eligibility=eligibility
    )

    observed = y.notna().cumsum()
    response = _ResponseDependenceSettings.from_model(lasso_model)
    members = pd.Index([])
    pooled: List[np.ndarray] = []
    dates_used = 0
    for date, corr in _iter_correlation_inputs(y, dates, response):
        # An eligibility frame already restricts the baseline partition to the eligible
        # responses. Without one the partition spans every column, so responses still in
        # their warm-up are removed here.
        partition = baseline.clusters[date].dropna()
        if lasso_model.warmup_period is not None:
            counts = observed.loc[:date].iloc[-1]
            warmed = counts.index[counts >= lasso_model.warmup_period]
            partition = partition.loc[partition.index.intersection(warmed, sort=False)]
        members = members.union(partition.index, sort=False)
        labels = partition.to_numpy()
        values = corr.reindex(index=partition.index, columns=partition.index).to_numpy(float)
        upper = np.triu_indices(len(labels), k=1)
        pairs = values[upper][labels[upper[0]] == labels[upper[1]]]
        pairs = pairs[np.isfinite(pairs)]
        if pairs.size:
            pooled.append(pairs)
            dates_used += 1
    if not pooled:
        raise ValueError(
            f"no baseline cluster holds two responses on any of {len(dates)} estimation dates"
        )
    within = np.concatenate(pooled)

    sample = y.loc[dates[0]:dates[-1], [column for column in y.columns if column in members]]
    excess = sample.kurt().dropna()
    if excess.empty:
        raise ValueError(
            "no response has four observations between the first and last estimation date; "
            f"the sample holds {len(sample)} rows"
        )
    median_excess = float(excess.median())
    return PartitionBonusCalibration(
        span=float(span),
        kappa_hat=max(0.0, median_excess / 3.0),
        rho_bar=float(np.median(within)),
        z=float(z),
        step=None if step is None else float(step),
        pair_observations=int(within.size),
        dates_used=dates_used,
    )
