"""Noise-floor calibration of the partition bonus: thresholds, estimated inputs, causality."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from factorlasso import (
    ClusterCorrelationTransform,
    ClusterSmootherType,
    DependenceMeasure,
    DistanceTransform,
    LassoModel,
    LassoModelType,
    PartitionBonusCalibration,
    calibrate_partition_bonus,
    compute_rolling_smoothed_clusters,
)
from factorlasso.cluster._smoothing import _correlation_input


def _panel(seed=17, periods=420):
    """Return two heavy-tailed response blocks, one late entrant and one short history."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2021-01-04", periods=periods)
    common = rng.standard_t(5, size=(periods, 2))
    columns = {}
    for block in range(2):
        for member in range(4):
            noise = 0.45 * rng.standard_t(5, size=periods)
            columns[f"b{block}{member}"] = common[:, block] + noise
    y = pd.DataFrame(columns, index=index)
    y.iloc[:150, 3] = np.nan
    y.iloc[:395, 7] = np.nan
    return y


def _model(**kwargs):
    """Return the partition-bonus configuration the calibration is asked about."""
    settings = dict(
        model_type=LassoModelType.FACTOR_CLUSTER_GROUP_LASSO,
        span=36,
        cluster_smoother_type=ClusterSmootherType.PARTITION_BONUS,
        smoother_delta=0.05,
    )
    settings.update(kwargs)
    return LassoModel(**settings)


def _reference(y, dates, model, eligibility=None):
    """Recompute the inputs pair by pair from the per-date dependence path."""
    baseline = compute_rolling_smoothed_clusters(
        y,
        dates,
        model.copy(kwargs={"cluster_smoother_type": ClusterSmootherType.NONE}),
        eligibility=eligibility,
    )
    pooled, dates_used, members = [], 0, set()
    for date in dates:
        corr = _correlation_input(y.loc[:date], model)
        partition = baseline.clusters[date].dropna()
        eligible = [
            asset for asset in partition.index
            if y.loc[:date, asset].notna().sum() >= model.warmup_period
            and (eligibility is None or bool(eligibility.loc[date, asset]))
        ]
        members.update(eligible)
        found = 0
        for position, left in enumerate(eligible):
            for right in eligible[position + 1:]:
                value = corr.loc[left, right]
                if partition[left] == partition[right] and np.isfinite(value):
                    pooled.append(value)
                    found += 1
        dates_used += found > 0
    excess = [
        stats.kurtosis(y.loc[dates[0]:dates[-1], asset].dropna(), fisher=True, bias=False)
        for asset in y.columns if asset in members
    ]
    kappa = max(0.0, float(np.nanmedian(excess)) / 3.0)
    return float(np.median(pooled)), len(pooled), dates_used, kappa


def test_thresholds_match_the_closed_form():
    """Both thresholds equal the formula written through variances."""
    span, kappa, rho, z, step = 36.0, 0.4, 0.69, 1.6449, 4.0
    calibration = PartitionBonusCalibration(
        span=span, kappa_hat=kappa, rho_bar=rho, z=z, step=step
    )
    level_variance = z ** 2 * (1.0 + kappa) * (1.0 - rho ** 2) ** 2 / span
    decay = (span - 1.0) / (span + 1.0)
    assert math.isclose(calibration.delta_level ** 2, level_variance, rel_tol=1e-13)
    assert math.isclose(
        calibration.delta_innovation ** 2,
        2.0 * (1.0 - decay ** step) * level_variance,
        rel_tol=1e-13,
    )
    without_step = PartitionBonusCalibration(span=span, kappa_hat=kappa, rho_bar=rho)
    assert without_step.delta_innovation is None


def test_thresholds_are_the_noise_of_a_simulated_ewma_correlation():
    """The level and the four-period change of an EWMA correlation have the stated deviations.

    Returns follow a bivariate Student t with 12 degrees of freedom, an elliptical law with
    excess kurtosis 6 / (nu - 4) and kurtosis parameter 2 / (nu - 4). Reading the excess
    kurtosis itself as ``kappa`` overstates the noise by a factor the last assertion detects.
    """
    rho, span, nu, step = 0.6, 60, 12.0, 4
    rng = np.random.default_rng(7)
    gaussian = rng.standard_normal((400_000, 2))
    returns = np.column_stack(
        [gaussian[:, 0], rho * gaussian[:, 0] + np.sqrt(1.0 - rho ** 2) * gaussian[:, 1]]
    ) * np.sqrt(nu / rng.chisquare(nu, size=len(gaussian)))[:, None]
    moments = pd.DataFrame(
        {"xx": returns[:, 0] ** 2, "yy": returns[:, 1] ** 2, "xy": returns[:, 0] * returns[:, 1]}
    ).ewm(span=span, adjust=False).mean().iloc[10 * span:]
    correlation = (moments["xy"] / np.sqrt(moments["xx"] * moments["yy"])).to_numpy()

    kappa = 2.0 / (nu - 4.0)
    calibration = PartitionBonusCalibration(span=span, kappa_hat=kappa, rho_bar=rho, step=step)
    level = correlation.std()
    innovation = (correlation[step:] - correlation[:-step]).std()
    assert level == pytest.approx(calibration.delta_level, rel=0.04)
    assert innovation == pytest.approx(calibration.delta_innovation, rel=0.04)
    misread = PartitionBonusCalibration(span=span, kappa_hat=3.0 * kappa, rho_bar=rho)
    assert level / misread.delta_level < 0.90


def test_calibration_matches_a_pair_by_pair_reference():
    """Pooled median correlation, pair count, dates and kurtosis equal a direct recomputation."""
    y = _panel()
    dates = list(y.index[[199, 249, 299, 349, 399, 419]])
    eligibility = pd.DataFrame(True, index=dates, columns=y.columns)
    eligibility.loc[dates[2]:, "b01"] = False
    model = _model()
    long_warmup = _model(warmup_period=40)

    for frame, settings in ((None, model), (eligibility, model), (None, long_warmup)):
        calibration = calibrate_partition_bonus(y, dates, settings, frame, z=1.2816, step=50.0)
        rho_bar, pairs, dates_used, kappa = _reference(y, dates, settings, frame)
        assert calibration.rho_bar == pytest.approx(rho_bar, rel=1e-10)
        assert calibration.kappa_hat == pytest.approx(kappa, rel=1e-10)
        assert calibration.pair_observations == pairs
        assert calibration.dates_used == dates_used == len(dates)
        assert calibration.span == 36.0 and calibration.z == 1.2816 and calibration.step == 50.0
        assert calibration.kappa_hat > 0.0
    # The eligibility frame and the warm-up each remove pairs the full panel would pool.
    unrestricted = calibrate_partition_bonus(y, dates, model).pair_observations
    assert calibrate_partition_bonus(y, dates, model, eligibility).pair_observations < unrestricted
    assert calibrate_partition_bonus(y, dates, long_warmup).pair_observations < unrestricted


def test_calibration_is_point_in_time():
    """Observations after the last estimation date change nothing."""
    y = _panel()
    dates = list(y.index[[199, 249, 299]])
    model = _model()
    truncated = calibrate_partition_bonus(y.loc[:dates[-1]], dates, model)
    disturbed = y.copy()
    disturbed.loc[disturbed.index > dates[-1]] = 25.0
    assert calibrate_partition_bonus(y, dates, model) == truncated
    assert calibrate_partition_bonus(disturbed, dates, model) == truncated
    assert calibrate_partition_bonus(y, dates + [y.index[419]], model) != truncated


def test_calibration_uses_the_unsmoothed_partitions():
    """The configured smoother, its delta and its anchors do not enter the calibration."""
    y = _panel()
    dates = list(y.index[[199, 249, 299, 349, 399]])
    reference = calibrate_partition_bonus(
        y, dates, _model(cluster_smoother_type=ClusterSmootherType.NONE)
    )
    assert calibrate_partition_bonus(y, dates, _model(smoother_delta=0.60)) == reference
    assert calibrate_partition_bonus(
        y, dates, _model(smoother_delta=0.60, recluster_freq="QE")
    ) == reference
    assert reference.delta_level == pytest.approx(
        math.sqrt(1.0 + reference.kappa_hat) * (1.0 - reference.rho_bar ** 2) / 6.0, rel=1e-13
    )


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"dependence_measure": DependenceMeasure.SPEARMAN}, "Pearson"),
        ({"distance_transform": DistanceTransform.CHORD}, "1 - rho"),
        ({"cluster_correlation_transform": ClusterCorrelationTransform.REMOVE_PC1},
         "untransformed"),
        ({"span": None}, "EWMA span"),
    ],
)
def test_calibration_rejects_settings_it_is_not_derived_for(settings, message):
    """A dependence measure, distance, transform or window outside the derivation raises."""
    y = _panel()
    with pytest.raises(ValueError, match=message):
        calibrate_partition_bonus(y, list(y.index[[199, 249]]), _model(**settings))


def test_calibration_reports_inputs_it_cannot_estimate():
    """Empty dates, singleton-only partitions and too few observations raise."""
    y = _panel()
    model = _model()
    with pytest.raises(ValueError, match="must not be empty"):
        calibrate_partition_bonus(y, [], model)
    with pytest.raises(ValueError, match="four observations"):
        calibrate_partition_bonus(y, [y.index[299]], model)
    alone = pd.DataFrame(False, index=[y.index[199], y.index[299]], columns=y.columns)
    alone["b00"] = True
    with pytest.raises(ValueError, match="no baseline cluster holds two responses"):
        calibrate_partition_bonus(y, list(alone.index), model, alone)


@pytest.mark.parametrize(
    "field, value",
    [("span", 0.0), ("kappa_hat", -0.1), ("rho_bar", 1.2), ("z", 0.0), ("step", -1.0),
     ("span", float("nan"))],
)
def test_calibration_inputs_are_validated(field, value):
    """Each input is checked against its admissible range."""
    inputs = dict(span=36.0, kappa_hat=0.2, rho_bar=0.5, z=1.0, step=1.0)
    inputs[field] = value
    with pytest.raises(ValueError, match=field):
        PartitionBonusCalibration(**inputs)
