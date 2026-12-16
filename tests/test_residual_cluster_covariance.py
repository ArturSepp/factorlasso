"""Residual structures, independent block means, and portfolio selection."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import factorlasso as fl


@pytest.fixture
def snapshot():
    """PSD residual dependence with distinct means, negative pairs, and zero-risk cash."""
    names = pd.Index(['a', 'b', 'c', 'd', 'e', 'cash'])
    loadings = np.array([.8, .6, .4, -.5, .7, .9])
    corr = np.outer(loadings, loadings)
    np.fill_diagonal(corr, 1.)
    dates = pd.date_range('2020-01-31', periods=3, freq='ME')
    prepared = fl.ResidualCorrelationData(
        correlation=pd.DataFrame(corr, index=names, columns=names),
        residual_returns=pd.DataFrame(np.ones((3, 6)), index=dates, columns=names),
        asset_metadata=pd.DataFrame(index=names), frequency='ME', span=3.,
        observation_date=dates[-1], estimation_date=dates[-1],
    )
    return fl.CurrentFactorCovarData(
        x_covar=pd.DataFrame([[.04]], index=['f'], columns=['f']),
        y_betas=pd.DataFrame({'f': [.5] * 6}, index=names),
        y_variances=pd.DataFrame({'residual_var': [.01, .04, .09, .04, .01, 0.]},
                                 index=names),
        clusters=pd.Series(['ME:1', 'ME:1', 'ME:1', 'ME:2', 'ME:2', 'ME:1'], index=names),
        estimation_date=dates[-1], residual_correlation=prepared,
    )


def test_public_choices():
    """The public enum names each supported covariance structure."""
    assert {x.value for x in fl.ResidualType} == {
        'orthogonal', 'empirical', 'exposure_cluster', 'residual_cluster', 'shrinkage'}


@pytest.mark.parametrize('amount', [0., .001, .1, .5, .75, 1.])
def test_shrinkage_preserves_marginals_and_factor_risk(snapshot, amount):
    """Compare against a convex combination of the two independent endpoint matrices."""
    empirical = snapshot.get_residual_covar(residual_type='empirical')
    diagonal = snapshot.get_residual_covar()
    expected = (1. - amount) * empirical + amount * diagonal
    options = dict(residual_type=fl.ResidualType.SHRINKAGE, residual_shrinkage=amount)
    actual = snapshot.get_residual_covar(**options)
    np.testing.assert_allclose(actual, expected, atol=1.e-15)
    np.testing.assert_array_equal(np.diag(actual), np.diag(diagonal))
    assert np.linalg.eigvalsh(actual).min() >= -1.e-14
    pd.testing.assert_frame_equal(
        actual, snapshot.get_residual_covar(residual_type='empirical',
                                             residual_corr_weight=1. - amount),
        rtol=1.e-15, atol=0.,
    )
    off_diagonal = ~np.eye(len(actual), dtype=bool)
    np.testing.assert_array_equal(actual.to_numpy()[off_diagonal],
                                  (1. - amount) * empirical.to_numpy()[off_diagonal])
    names = ['d', 'b', 'cash']
    total = snapshot.get_y_covar(.6, assets=names, **options)
    factor_only = snapshot.get_y_covar(0., assets=names)
    pd.testing.assert_frame_equal(total, factor_only + .6 * expected.loc[names, names])


def test_shrinkage_rolling_asof_and_default(snapshot):
    """Reuse a prepared correlation at updated marginal risk, including the string spelling."""
    options = dict(residual_type='shrinkage')
    pd.testing.assert_frame_equal(
        snapshot.get_residual_covar(**options),
        snapshot.get_residual_covar(residual_type='empirical', residual_corr_weight=.5),
        check_exact=True,
    )
    second_date = snapshot.estimation_date + pd.Timedelta(days=5)
    variances = snapshot.y_variances.copy()
    variances.loc['a', 'residual_var'] *= 4
    updated = replace(snapshot, estimation_date=second_date, y_variances=variances)
    rolling = fl.RollingFactorCovarData({snapshot.estimation_date: snapshot, second_date: updated})
    dates = pd.DatetimeIndex([snapshot.estimation_date, second_date]) + pd.Timedelta(days=1)
    residual = rolling.get_residual_covars(**options, dates=dates, residual_shrinkage=.25)
    total = rolling.get_y_covars(**options, dates=dates, residual_shrinkage=.25)
    for t, data in zip(dates, [snapshot, updated]):
        expected = data.get_residual_covar(residual_type='empirical', residual_corr_weight=.75)
        pd.testing.assert_frame_equal(residual[t], expected, rtol=1.e-15, atol=0.)
        direct = data.get_residual_covar(**options, residual_shrinkage=.25)
        pd.testing.assert_frame_equal(residual[t], direct, check_exact=True)
        pd.testing.assert_frame_equal(total[t], data.get_y_covar(0.) + expected)
    assert residual[dates[1]].loc['a', 'b'] == pytest.approx(2 * residual[dates[0]].loc['a', 'b'])


def test_shrinkage_causality_and_endpoints(snapshot):
    """Only a positive retained fraction with nonzero scale needs an available estimate."""
    data = replace(snapshot, residual_correlation=None)
    options = dict(residual_type='shrinkage')
    pd.testing.assert_frame_equal(data.get_y_covar(**options, residual_shrinkage=1.),
                                  data.get_y_covar(), check_exact=True)
    pd.testing.assert_frame_equal(data.get_y_covar(0., **options), data.get_y_covar(0.))
    with pytest.raises(ValueError, match='prepared'):
        data.get_residual_covar(**options)
    with pytest.raises(ValueError, match='available'):
        replace(snapshot, estimation_date=pd.Timestamp('2020-02-29')).get_y_covar(**options)


@pytest.mark.parametrize('amount', [-.1, 1.1, np.nan, np.inf, True, '0.5', [0.5]])
def test_shrinkage_invalid_amount(snapshot, amount):
    """Reject invalid intensities even when neither a fit nor a residual is requested."""
    options = dict(residual_type='shrinkage', residual_shrinkage=amount)
    with pytest.raises(ValueError, match='residual_shrinkage'):
        snapshot.get_y_covar(0., **options)
    with pytest.raises(ValueError, match='residual_shrinkage'):
        fl.RollingFactorCovarData().get_residual_covars(**options)


def test_shrinkage_rejects_conflicting_options(snapshot):
    """Prevent a second shrinkage step or an ignored parameter."""
    with pytest.raises(ValueError, match='residual_corr_weight'):
        snapshot.get_y_covar(residual_type='shrinkage', residual_corr_weight=.5)
    for kind in ['orthogonal', 'empirical', 'exposure_cluster', 'residual_cluster']:
        with pytest.raises(ValueError, match='residual_shrinkage'):
            snapshot.get_residual_covar(residual_type=kind, residual_shrinkage=.3)


@pytest.mark.parametrize('kind', ['exposure_cluster', 'residual_cluster'])
@pytest.mark.parametrize('rho', [0., .5, 1.])
def test_independent_block_reference(snapshot, kind, rho):
    """Signed block means preserve marginals and PSD, excluding cash from clustering."""
    corr = snapshot.residual_correlation.correlation.iloc[:-1, :-1]
    if kind == 'exposure_cluster':
        labels = snapshot.clusters.loc[corr.index]
    else:
        labels, _, _ = fl.compute_clusters_from_corr_matrix(
            corr, cutoff_fraction=.6, linkage_method='ward', distance_transform='one_minus_rho')
    target = np.eye(6)
    for _, members in labels.groupby(labels):
        ids = corr.index.get_indexer(members.index)
        block = corr.loc[members.index, members.index].to_numpy()
        n = len(ids)
        if n > 1:
            # Independent row-sum formula, rather than the implementation's upper triangle.
            mean = (block.sum() - np.trace(block)) / (n * (n - 1))
            target[np.ix_(ids, ids)] = rho * mean
    np.fill_diagonal(target, 1.)
    v = snapshot.y_variances.residual_var.to_numpy()
    expected = target * np.sqrt(np.outer(v, v))
    actual = snapshot.get_residual_covar(residual_type=kind, residual_corr_weight=rho)
    np.testing.assert_allclose(actual, expected, atol=1e-15)
    np.testing.assert_array_equal(np.diag(actual), v)
    assert np.linalg.eigvalsh(actual).min() >= -1e-14
    total = snapshot.get_y_covar(residual_type=kind, residual_corr_weight=rho)
    np.testing.assert_allclose(total, snapshot.get_y_covar(0.) + expected, atol=1e-15)
    np.testing.assert_array_equal(np.diag(total), np.diag(snapshot.get_y_covar()))
    if kind == 'exposure_cluster' and rho:
        assert actual.loc['d', 'e'] < 0
        assert actual.loc['a', 'd'] == 0


@pytest.mark.parametrize('kind', ['exposure_cluster', 'residual_cluster'])
def test_selection_rename_persistence_and_asof_preserve_full_universe(snapshot, kind, tmp_path):
    """Portfolio selection must not recompute block means or recut residual clusters."""
    full = snapshot.get_y_covar(residual_type=kind)
    mapping = {'b': 'B', 'a': 'A'}
    expected = full.loc[list(mapping), list(mapping)].rename(index=mapping, columns=mapping)
    selected = snapshot.filter_on_tickers(mapping)
    pd.testing.assert_frame_equal(selected.get_y_covar(residual_type=kind), expected)
    pd.testing.assert_frame_equal(snapshot.get_y_covar(assets=['b', 'a'], residual_type=kind),
                                  full.loc[['b', 'a'], ['b', 'a']])
    path = tmp_path / 'selected.xlsx'
    selected.save(str(path))
    loaded = fl.CurrentFactorCovarData.load(str(path))
    pd.testing.assert_frame_equal(loaded.get_y_covar(residual_type=kind), expected)
    rolling = fl.RollingFactorCovarData({snapshot.estimation_date: loaded})
    later = pd.Timestamp('2020-04-15')
    pd.testing.assert_frame_equal(rolling.get_y_covars(residual_type=kind, dates=[later])[later],
                                  expected)
    twice = loaded.filter_on_tickers(['A', 'B'])
    pd.testing.assert_frame_equal(twice.get_y_covar(residual_type=kind),
                                  expected.loc[['A', 'B'], ['A', 'B']])


@pytest.mark.parametrize('kind', ['exposure_cluster', 'residual_cluster'])
def test_causal_validation_and_zero_weights(snapshot, kind):
    """No prepared state is required for zero risk/retention; positive risk is causal."""
    missing = replace(snapshot, residual_correlation=None, clusters=None)
    pd.testing.assert_frame_equal(missing.get_y_covar(residual_type=kind, residual_corr_weight=0.),
                                  missing.get_y_covar())
    pd.testing.assert_frame_equal(missing.get_y_covar(0., residual_type=kind),
                                  missing.get_y_covar(0.))
    with pytest.raises(ValueError, match='prepared'):
        missing.get_y_covar(residual_type=kind)
    with pytest.raises(ValueError, match='available'):
        replace(snapshot, estimation_date=pd.Timestamp('2020-02-29')).get_y_covar(
            residual_type=kind)
    with pytest.raises(ValueError, match='nonnegative'):
        snapshot.get_y_covar(-1., residual_type=kind)
    with pytest.raises(ValueError, match='residual_corr_weight'):
        snapshot.get_y_covar(residual_type=kind, residual_corr_weight=1.1)


def test_missing_exposure_labels_and_small_universes(snapshot):
    """Exposure labels are required only for eligible assets; singleton targets are diagonal."""
    with pytest.raises(ValueError, match='cluster'):
        replace(snapshot, clusters=None).get_y_covar(residual_type='exposure_cluster')
    labels = snapshot.clusters.copy()
    labels.loc['a'] = np.nan
    with pytest.raises(ValueError, match='cluster'):
        replace(snapshot, clusters=labels).get_y_covar(residual_type='exposure_cluster')
    labels.loc['a'] = 'ME:1'
    labels.loc['cash'] = np.nan
    replace(snapshot, clusters=labels).get_y_covar(residual_type='exposure_cluster')
    for count in (0, 1):
        variances = snapshot.y_variances.copy()
        variances.iloc[count:, variances.columns.get_loc('residual_var')] = 0.
        small = replace(snapshot, y_variances=variances, clusters=None)
        for kind in ('exposure_cluster', 'residual_cluster'):
            pd.testing.assert_frame_equal(small.get_y_covar(residual_type=kind),
                                          small.get_y_covar())
