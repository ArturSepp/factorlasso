"""Independent controls for the dated provider boundary."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import factorlasso as fl


def levels():
    grid = pd.date_range('2019-12-31', periods=13, freq='ME')
    returns = np.array([[i / 100., (-1)**i / 10.] for i in range(13)])
    return pd.DataFrame(np.exp(returns.cumsum(axis=0)), index=grid, columns=['a', 'b'])


def request(x, **options):
    return fl.CovarianceRequest(cutoff=x.index[-1], available_through=x.index[-1],
                                factor_order=tuple(x), currency='USD', **options)


def test_causal_ewma_against_weighted_sum_and_prefix_identity():
    x = levels()
    spec = request(x, span=3)
    result = fl.estimate_rolling_factor_covariance(x, spec)
    r = np.log(x).diff().iloc[1:]
    assert list(result.matrices) == list(x.index[3::3])
    for i, (date, matrix) in enumerate(result.matrices.items(), 1):
        n = i * 3
        w = .5 ** np.arange(n - 1, -1, -1)
        prefix = r.iloc[:n].to_numpy()
        scores = prefix - np.average(prefix, weights=w, axis=0)
        expected = 3 * scores.T @ (w[:, None] * scores) / (w.sum() - w @ w / w.sum())
        np.testing.assert_allclose(matrix, expected, atol=1e-14)
        assert list(matrix) == list(x) and matrix.attrs['validated']
        assert matrix.attrs['units'] == 'quarterly'
        assert matrix.attrs['provider_version'] == fl.__version__
        assert matrix.attrs['last_observation'] == date.isoformat()
        assert matrix.attrs['min_eigenvalue'] >= -1e-12
        early = fl.estimate_rolling_factor_covariance(x.loc[:date], request(x.loc[:date], span=3))
        pd.testing.assert_frame_equal(early.matrices[date], matrix, check_exact=True)
        assert early.matrices[date].attrs == matrix.attrs
    annual = fl.estimate_rolling_factor_covariance(x, replace(spec, units='annual'))
    np.testing.assert_allclose(annual.matrices[date], matrix * 4)
    assert annual.matrices[date].attrs['result_id'] != matrix.attrs['result_id']


def test_holiday_burn_in_missing_levels_and_last_eligible_date():
    x = levels()[['a']]
    end = x.index[-1]
    spec = request(x, min_periods=4)
    x = x.rename(index={end: end - pd.Timedelta(days=1)})
    x.iloc[1] = np.nan
    result = fl.estimate_rolling_factor_covariance(x, spec)
    assert result.diagnostics[x.index[3]]['status'] == 'burn_in'
    assert x.index[3] not in result.matrices
    assert result.matrices[end].shape == (1, 1)
    assert result.matrices[end].attrs['coverage'] == [10]
    assert result.matrices[end].attrs['last_observation'] == x.index[-1].isoformat()
    limited = replace(spec, available_through=x.index[6])
    assert max(fl.estimate_rolling_factor_covariance(x, limited).matrices) == x.index[6]
    delayed = pd.Series(x.index, index=x.index)
    delayed.iloc[-1] = end + pd.Timedelta(days=2)
    late = fl.estimate_rolling_factor_covariance(x, spec, received_at=delayed)
    assert late.matrices[end].attrs['coverage'] == [9]


def test_permutations_sample_variance_and_scaling():
    x = levels()
    a = fl.estimate_sample_covariance(x, periods_per_year=12, units='annual')
    np.testing.assert_allclose(a, np.cov(x.T, ddof=1) * 12)
    b = fl.estimate_sample_covariance(x[['b']])
    assert b.shape == (1, 1)
    assert b.iat[0, 0] == pytest.approx(x.b.var())
    for bad in (x.iloc[:1], x.assign(a=np.nan)):
        with pytest.raises(ValueError):
            fl.estimate_sample_covariance(bad)
    original = fl.estimate_rolling_factor_covariance(x, request(x, demean=False))
    y = x[['b', 'a']]
    reordered = fl.estimate_rolling_factor_covariance(y, request(y, demean=False))
    for d, frame in original.matrices.items():
        np.testing.assert_allclose(frame, reordered.matrices[d].loc[x.columns, x.columns])
    with pytest.raises(ValueError, match='order'):
        fl.estimate_rolling_factor_covariance(y, request(x))
    with pytest.raises(ValueError):
        request(x, span=0)
    with pytest.raises(ValueError):
        replace(request(x), available_through=x.index[-1] + pd.Timedelta(1))


def inputs():
    z = np.log(levels()).diff().iloc[1:]
    z.columns = ['A', 'B']
    meta = pd.DataFrame(dict(frequency='ME', beta_span=8, annualisation_factor=12,
                             residual_scale=1.), index=z.columns)
    f = pd.DataFrame([[.0225]], index=['market'], columns=['market'])
    b = pd.DataFrame({'market': [1., 1.]}, index=z.columns)
    v = pd.Series(.01, index=z.columns)
    spec = fl.CovarianceRequest(
        cutoff=z.index[-1], available_through=z.index[-1], factor_order=('market',),
        asset_order=tuple(z), units='annual', currency='USD')
    return z, meta, f, b, v, spec


def test_assembly_retention_stress_and_pooled_sleeve():
    z, meta, f, b, v, spec = inputs()
    def estimate(**kw):
        return fl.estimate_covariance_scenarios(f, b, spec, residuals=z, metadata=meta,
                                                residual_variance=v, **kw)
    result = estimate()
    base = result['diagonal']
    np.testing.assert_allclose(base, [[.0325, .0225], [.0225, .0325]])
    np.testing.assert_allclose(result['shrunk'], (base + result['empirical']) / 2)
    np.testing.assert_allclose(estimate(retention=0)['shrunk'], base)
    np.testing.assert_allclose(estimate(retention=1)['shrunk'], result['empirical'])
    assert not np.allclose(result['empirical'], result['adverse'])
    assert result['empirical'].attrs['overlap'][0][1] == len(z)
    assert result['adverse'].attrs['input_id'] != result['empirical'].attrs['input_id']
    for matrix in result.values():
        assert matrix.attrs['units'] == 'annual'
        assert np.linalg.eigvalsh(matrix).min() >= -1e-12
    w = pd.DataFrame({'sleeve': [.25, .75]}, index=z.columns)
    pooled = estimate(holdings=w)
    np.testing.assert_allclose(pooled['empirical'], w.T @ result['empirical'] @ w)
    calibrated = estimate(retention='auto')
    assert 0 <= calibrated['shrunk'].attrs['retention'] <= 1


def test_sparse_history_reports_overlap_and_never_repairs_or_substitutes():
    z, meta, f, b, v, spec = inputs()
    z.iloc[:6, 1] = np.nan
    z.iloc[6:, 0] = np.nan
    with pytest.raises(ValueError, match='overlap'):
        fl.estimate_covariance_scenarios(f, b, spec, residuals=z, metadata=meta)
    alt = fl.estimate_covariance_scenarios(f, b, spec, residuals=z, metadata=meta,
                                           missing_policy='zero_innovation')
    assert alt['empirical'].attrs['missing_policy'] == 'zero_innovation'
    assert alt['empirical'].attrs['overlap'][0][1] == 0
    np.testing.assert_allclose(np.diag(alt['diagonal']), .0225 + z.var() * 12)
    with pytest.raises(ValueError, match='positive semidefinite'):
        fl.estimate_covariance_scenarios(-f, b, spec, residual_variance=v)
    with pytest.raises(ValueError, match='future'):
        f.attrs['as_of'] = spec.cutoff + pd.Timedelta(days=1)
        fl.estimate_covariance_scenarios(f, b, spec, residual_variance=v)


def test_cluster_and_calendar_hac_are_labelled_joint_matrices():
    x = pd.DataFrame({'a': [1., 2., -1., 4.], 'b': [2., 1., 0., 3.]})
    g = pd.Series(['a', 'b', 'a', 'c'])
    cluster = fl.estimate_influence_covariance(x, groups=g, parameters=2, correction=True)
    by_group = x.groupby(g).sum()
    np.testing.assert_allclose(cluster, (by_group.T @ by_group) * (3/2) * (3/2))
    assert cluster.index.equals(x.columns) and cluster.attrs['groups'] == 3
    t = pd.Series(pd.to_datetime(['2020-03-31', '2020-03-31', '2020-09-30', '2020-12-31']))
    hac = fl.estimate_influence_covariance(x, dates=t, frequency='QE', hac_lags=1)
    values = x.groupby(t).sum().resample('QE').sum().to_numpy()
    cross = values[1:].T @ values[:-1]
    np.testing.assert_allclose(hac, values.T @ values + .5 * (cross + cross.T))
    assert hac.attrs['periods'] == 4
    with pytest.raises(ValueError):
        fl.estimate_influence_covariance(x, groups=g.iloc[::-1])
    with pytest.raises(ValueError):
        fl.estimate_influence_covariance(x, groups=g, dates=t)


def test_axis_names_and_declared_horizons_survive_export():
    z, _, f, b, v, spec = inputs()
    b.index = b.index.rename("strategy")
    diagonal = fl.estimate_covariance_scenarios(
        f / 4, b, spec, factor_units='quarterly', residual_variance=v)['diagonal']
    assert diagonal.index.name == diagonal.columns.name == "strategy"
    assert diagonal.reset_index().columns[0] == "strategy"
    np.testing.assert_allclose(diagonal, [[.0325, .0225], [.0225, .0325]])
    assert diagonal.attrs["scale"] == 4
    q = levels().iloc[::3]
    path = fl.estimate_rolling_factor_covariance(q, request(q, return_frequency="QE"))
    assert path.matrices[max(path.matrices)].attrs["scale"] == 1.
    assert path.matrices[max(path.matrices)].attrs["coverage"] == [4, 4]


def test_late_observation_does_not_contaminate_prior_inputs():
    x = levels()
    spec = request(x, window_start=x.index[3])
    receipts = x.index.to_series()
    receipts.iloc[6] = x.index[10]
    first = fl.estimate_rolling_factor_covariance(x, spec, received_at=receipts)
    x.iloc[6] *= 20
    x.iloc[2] *= 30
    later = fl.estimate_rolling_factor_covariance(x, spec, received_at=receipts)
    assert first.diagnostics == later.diagnostics
    assert first.matrices[x.index[-1]].attrs['coverage'] == [7, 7]


def test_score_and_sample_exports_identify_inputs_and_effective_dates():
    x = levels()
    dates = x.index.to_series()
    scores = fl.estimate_influence_covariance(x, dates=dates, frequency="ME")
    sample = fl.estimate_sample_covariance(x)
    for frame in (scores, sample):
        assert frame.attrs["provider_version"] == fl.__version__
        assert frame.attrs["last_observation"] == x.index[-1].isoformat()
        assert frame.attrs["min_eigenvalue"] >= -1e-12
        assert len(frame.attrs["matrix_sha256"]) == 64
    groups = pd.Series(np.arange(len(x)) % 3, index=x.index)
    a = fl.estimate_influence_covariance(x, groups=groups)
    b = fl.estimate_influence_covariance(x, groups=groups + 1)
    assert a.attrs["input_id"] != b.attrs["input_id"]
    assert a.attrs["matrix_sha256"] == b.attrs["matrix_sha256"]
    assert a.attrs["result_id"] != b.attrs["result_id"]


def test_dated_export_rejects_inconsistent_declared_currency():
    x = levels()
    x.attrs["currency"] = "EUR"
    with pytest.raises(ValueError, match="currency"):
        fl.estimate_rolling_factor_covariance(x, request(x))


@pytest.mark.parametrize("frequency", ["B", "D"])
def test_close_never_sees_weekend_or_later_intraday_observation(frequency):
    dates = pd.to_datetime(["2026-12-10", "2026-12-11", "2026-12-11 15:00",
                            "2026-12-12", "2026-12-14"], format="mixed")
    x = pd.DataFrame({"a": [1., 2., 3., 4., 6.]}, index=dates)
    spec = request(x, return_frequency=frequency, review_frequency=frequency, demean=False)
    friday = dates[1]
    early = replace(spec, cutoff=friday, available_through=friday)
    expected = fl.estimate_rolling_factor_covariance(x, early).matrices[friday]
    for received in (None, dates.to_series()):
        result = fl.estimate_rolling_factor_covariance(x, spec, received_at=received)
        assert result.matrices[friday].attrs == expected.attrs
        pd.testing.assert_frame_equal(result.matrices[friday], expected, check_exact=True)
        for date, frame in result.matrices.items():
            assert pd.Timestamp(frame.attrs["last_observation"]) <= date


def test_scenarios_reject_inconsistent_availability_and_mismatched_inputs():
    _, _, f, b, v, spec = inputs()
    f.attrs["available_through"] = spec.cutoff + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="future"):
        fl.estimate_covariance_scenarios(f, b, spec, residual_variance=v)
    f.attrs.clear()
    f.attrs["matrix_sha256"] = "stale"
    with pytest.raises(ValueError, match="fingerprint"):
        fl.estimate_covariance_scenarios(f, b, spec, residual_variance=v)
