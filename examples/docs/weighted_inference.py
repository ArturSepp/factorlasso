"""Offline weighted regression and mean inference with independent covariance checks."""
from enum import Enum
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, t as student_t

from factorlasso import (
    aggregate_influence_calendar, compute_hac_covariance, delta_method_hac_intervals,
    calibrate_covariance_moments, estimate_influence_covariance,
    joint_wls_gaussian_region,
    compute_ar1_interval, compute_wls_hac_geometry, compute_wls_hac_statistics,
    gaussian_critical_value, weighted_mean_hac_expectation,
    compute_weighted_mean_hac_geometry, gaussian_quadratic_quantile,
    quadratic_confidence_summary, linear_confidence_intervals, bootstrap_weighted_means,
    quadratic_scalar_confidence_summary, positive_part_confidence_summary,
)


def compare_standard_errors():
    """Separate observation dispersion, mean uncertainty and interval calibration."""
    observations = .5 + np.array([-2., -2., -1., -1., 1., 1., 2., 2.])
    n = len(observations)
    no_factors = np.empty((n, 0))
    classic_se = observations.std(ddof=1)/np.sqrt(n)
    hc = compute_wls_hac_statistics(no_factors, observations, hac_lags=0,
                                    return_covariance=True)
    hac = compute_wls_hac_statistics(no_factors, observations, hac_lags=2,
                                     return_covariance=True)
    hc_interval = linear_confidence_intervals(hc.coefficients, hc.covariance)
    hac_interval = linear_confidence_intervals(hac.coefficients, hac.covariance)

    residual = observations-observations.mean()
    # Independent pair sum; neither the package kernel nor its SVD enters this reference.
    pair_sum = sum(max(0., 1-abs(i-j)/3)*residual[i]*residual[j]
                   for i in range(n) for j in range(n))
    reference_variance = pair_sum/(n*(n-1))
    np.testing.assert_allclose(hac.covariance, [[reference_variance]], rtol=1e-13)
    np.testing.assert_allclose(hc.standard_error, [classic_se], rtol=1e-13)
    np.testing.assert_allclose(hc.coefficients, hac.coefficients, atol=1e-14)
    np.testing.assert_allclose(hac.coefficients, [.5], atol=1e-14)
    np.testing.assert_allclose(classic_se**2, 5/14, rtol=1e-13)
    np.testing.assert_allclose(reference_variance, 31/42, rtol=1e-13)
    for result, error in ((hc_interval, classic_se),
                          (hac_interval, np.sqrt(reference_variance))):
        expected = observations.mean()+norm.ppf(.975)*error*np.array([-1., 1.])
        np.testing.assert_allclose([result['lower'][0], result['upper'][0]], expected)
        assert result['status'] == 'approximate_conditional'
    classic_t_interval = observations.mean()+student_t.ppf(.975, n-1)*classic_se*np.array([-1., 1.])
    np.testing.assert_allclose(student_t.cdf((classic_t_interval-observations.mean())/classic_se,
                                            n-1), [.025, .975], atol=1e-12)

    # Reordering preserves the sample SD but changes the time-lag products.
    permuted = observations[[0, 6, 1, 7, 2, 4, 3, 5]]
    reordered = compute_wls_hac_statistics(no_factors, permuted, hac_lags=2)
    np.testing.assert_allclose(permuted.std(ddof=1), observations.std(ddof=1))
    assert reordered.standard_error[0] < classic_se < hac.standard_error[0]

    # Independent AR(1) covariance-matrix calculation and finite-lag variance identity.
    size, phi = 1000, .5
    covariance = phi**np.abs(np.arange(size)[:, None]-np.arange(size)[None, :])
    mean_weights = np.full(size, 1/size)
    finite_inflation = 1+2*sum((1-lag/size)*phi**lag for lag in range(1, size))
    np.testing.assert_allclose(size*(mean_weights @ covariance @ mean_weights),
                               finite_inflation, rtol=1e-13)
    limit_inflation = (1+phi)/(1-phi)
    np.testing.assert_allclose(limit_inflation, 3.)
    np.testing.assert_allclose(np.sqrt(finite_inflation), np.sqrt(3.), rtol=1e-3)
    np.testing.assert_allclose(np.sqrt(limit_inflation), 1.73, atol=.005)

    # Weight concentration explains iid variance; cross-date covariance is additional.
    ewma_weights = .9**np.arange(23, -1, -1)
    normalized = ewma_weights/ewma_weights.sum()
    effective_n = ewma_weights.sum()**2/(ewma_weights @ ewma_weights)
    np.testing.assert_allclose(normalized @ normalized, 1/effective_n)
    temporal = phi**np.abs(np.arange(24)[:, None]-np.arange(24)[None, :])
    assert normalized @ temporal @ normalized > 1/effective_n
    return dict(classic_se=classic_se, hac_se=hac.standard_error[0],
                hc_interval=hc_interval, hac_interval=hac_interval,
                classic_t_interval=classic_t_interval)


def run_example():
    """Verify coefficients, a full sandwich, a contrast and weighted mean calibration."""
    rng = np.random.default_rng(2026100402)
    x = rng.normal(size=(24, 2))
    design = np.column_stack((np.ones(24), x))
    weights = .9**np.arange(23, -1, -1)
    response = design @ [1., .8, -.3] + rng.normal(size=24)
    statistics = compute_wls_hac_statistics(
        x, response, weights, hac_lags=2, return_covariance=True)
    bread = np.linalg.inv(design.T @ (weights[:, None]*design))
    reference = bread @ design.T @ (weights*response)
    scores = weights[:, None]*design*(response-design @ reference)[:, None]
    meat = np.zeros((3, 3))
    for t in range(24):
        for s in range(24):
            meat += max(0., 1-abs(t-s)/3)*np.outer(scores[t], scores[s])
    covariance = 24/21*bread @ meat @ bread
    np.testing.assert_allclose(statistics.coefficients, reference, atol=1e-13)
    np.testing.assert_allclose(statistics.covariance, covariance, rtol=1e-12)

    geometry = compute_wls_hac_geometry(design, weights, hac_lags=2, coefficient=1)
    estimate, standard_error = geometry.statistics(response)
    critical = gaussian_critical_value(geometry, np.eye(24), alpha=.05)
    interval = (estimate-critical*standard_error, estimate+critical*standard_error)
    np.testing.assert_allclose(estimate, reference[1])
    np.testing.assert_allclose(standard_error**2, covariance[1, 1])
    assert interval[0][0] <= estimate[0] <= interval[1][0]

    contrast = np.array([0., 1., -1.])
    contrast_geometry = compute_wls_hac_geometry(design, weights, 2, contrast=contrast)
    contrast_estimate, contrast_se = contrast_geometry.statistics(response)
    np.testing.assert_allclose(contrast_estimate, contrast @ reference)
    np.testing.assert_allclose(contrast_se**2, contrast @ covariance @ contrast)

    mean = compute_wls_hac_statistics(np.empty((24, 0)), response, weights, hac_lags=2)
    mean_geometry = compute_wls_hac_geometry(np.ones((24, 1)), weights, 2, coefficient=0)
    np.testing.assert_allclose(mean.coefficients, np.average(response, weights=weights))
    np.testing.assert_allclose(mean_geometry.statistics(response)[1], mean.standard_error)
    ar_interval = compute_ar1_interval(mean_geometry, response, phi_max=.7, cells=41)
    assert ar_interval.retained_cells.all()
    assert ar_interval.delta == 0
    np.testing.assert_allclose(ar_interval.upper-ar_interval.lower,
                               2*ar_interval.critical_value*mean.standard_error)
    q = weights/weights.sum()*.8
    initialized = compute_weighted_mean_hac_geometry(q, calendar=np.arange(24), bandwidth=3.)
    np.testing.assert_allclose(initialized.statistics(response)[0], q @ response)
    np.testing.assert_allclose(initialized.target_contrast, [.8])
    np.testing.assert_allclose(gaussian_quadratic_quantile([2., 2.]), 2*chi2.ppf(.95, 2))
    summary = quadratic_confidence_summary([0., 0.], np.eye(2), 2*np.eye(2))
    assert summary['noise_adjusted'] == -4
    np.testing.assert_allclose(summary['upper'], 2*chi2.ppf(.95, 2))
    bootstrap = bootstrap_weighted_means(response[:, None], q[:, None],
                                         calendar=np.arange(24), bandwidth=3., draws=199, seed=4)
    np.testing.assert_allclose(bootstrap['estimate'], q @ response)
    np.testing.assert_allclose(bootstrap['covariance'][0, 0],
                               initialized.statistics(response)[1][0]**2)
    bootstrap_interval = linear_confidence_intervals(
        bootstrap['estimate'], bootstrap['covariance'], method='bootstrap_t',
        errors=bootstrap['errors'], replicate_standard_errors=bootstrap['standard_errors'])
    assert bootstrap_interval['status'] == 'bootstrap_approximation_unvalidated'
    panels = bootstrap_weighted_means(response[:, None], q[:, None],
        calendar=np.arange(24), bandwidth=3., draws=199, seed=4, return_residuals=True)
    np.testing.assert_array_equal(panels['errors'], bootstrap['errors'])
    panel_means = np.sum(panels['residual_draws'] * q[None, :, None], axis=1)
    np.testing.assert_allclose(panel_means-panels['estimate'], panels['errors'], atol=1e-14)
    expectation = weighted_mean_hac_expectation(q[:, None],
        observed=np.ones((24, 1), dtype=bool), calendar=np.arange(24),
        covariance_shape=np.eye(24), bandwidth=3.)
    np.testing.assert_allclose(expectation['true_covariance'], [[q @ q]])
    np.testing.assert_allclose(expectation['expected_hac_covariance'],
                               [[np.trace(initialized.quadratic)]])
    calibrated = calibrate_covariance_moments(bootstrap['covariance'],
        expected_covariance=expectation['expected_hac_covariance'],
        target_covariance=expectation['true_covariance'])
    np.testing.assert_allclose(calibrated['covariance'],
        bootstrap['covariance']*(q @ q)/np.trace(initialized.quadratic))
    joint = bootstrap_weighted_means(response[:, None], q[:, None],
        calendar=np.arange(24), bandwidth=3., draws=199, seed=4, return_covariances=True)
    np.testing.assert_array_equal(joint['errors'], bootstrap['errors'])
    np.testing.assert_allclose(joint['covariance_draws'][:, 0, 0],
                               joint['standard_errors'][:, 0]**2)
    return statistics, interval, ar_interval


def check_joint_region():
    """Verify the one-asset joint region against independent chi-square algebra."""
    observations = np.array([-.4, .2, 1.1, -.7, .8, .1, .3, -.2])
    n = len(observations)
    joint = joint_wls_gaussian_region(
        np.empty((n, 0)), observations[:, None], np.ones((n, 1)),
        covariance_shape=np.eye(n))
    expected_variance = (n-1)*observations.var(ddof=1)/chi2.ppf([.9875, .0125], n-1)
    np.testing.assert_allclose([joint['variance_lower'][0], joint['variance_upper'][0]],
                               expected_variance, rtol=2e-7)
    radius = norm.isf(.0125)*np.sqrt(expected_variance[1]/n)
    np.testing.assert_allclose(joint['coefficient_lower'], [[observations.mean()-radius]],
                               rtol=2e-7)


def check_scalar_intervals():
    """Check scalar targets and the positive-part upper endpoint independently."""
    mean = np.array([.3, -.2, .5])
    covariance = np.array([[.1, .08, -.02], [.08, .2, .03], [-.02, .03, .08]])
    weights = np.array([2., .5, 1.])
    quadratic = quadratic_scalar_confidence_summary(mean, covariance, np.diag(weights))
    positive = positive_part_confidence_summary(mean, covariance, weights)
    np.testing.assert_allclose(quadratic['observed'], sum(weights*mean**2))
    np.testing.assert_allclose(quadratic['noise'], sum(weights*np.diag(covariance)))
    np.testing.assert_allclose(positive['observed'], sum(weights*mean**2*(mean > 0)))
    transformed = np.diag(np.sqrt(weights)) @ covariance @ np.diag(np.sqrt(weights))
    largest = np.linalg.eigvalsh(transformed)[-1]
    reference_upper = (np.sqrt(sum(weights*mean**2*(mean > 0)))+norm.ppf(.975)*np.sqrt(largest))**2
    np.testing.assert_allclose(positive['upper'], reference_upper)
    assert quadratic['lower'] <= quadratic['upper']
    assert positive['lower'] <= positive['upper']
    assert positive['status'] == 'known_covariance_formula_plugin_unvalidated'


def check_joint_hac_targets():
    """Aggregate native equations and verify two-stage uncertainty independently."""
    rng = np.random.default_rng(91)
    dates = pd.date_range('2000-01-01', periods=120, freq='MS')
    vx = rng.normal(size=120)
    equity = -.008*vx + .01*rng.normal(size=120)
    asset = .4*equity + .004*rng.normal(size=120)
    weights = (35/37)**np.arange(119, -1, -1)
    fit = compute_wls_hac_statistics(equity[:, None], asset, weights,
                                      return_influence=True)
    conversion = compute_wls_hac_statistics(vx[:, None], equity, weights,
                                             return_influence=True)
    a, b = fit.coefficients[1], conversion.coefficients[1]
    scores = pd.DataFrame({'a': fit.influence[:, 1], 'b': conversion.influence[:, 1]},
                          index=dates)
    quarterly = aggregate_influence_calendar(scores, frequency='Q')
    result = delta_method_hac_intervals([a*b], quarterly, [[b, a]], hac_lags=1)
    # Independent dense kernel and explicit product-rule reference.
    t = np.arange(len(quarterly))
    kernel = np.maximum(0., 1-np.abs(t[:, None]-t[None, :])/2)
    joint = quarterly.to_numpy().T @ kernel @ quarterly.to_numpy()
    reference = b*b*joint[0, 0] + a*a*joint[1, 1] + 2*a*b*joint[0, 1]
    np.testing.assert_allclose(compute_hac_covariance(quarterly, 1), joint, atol=1e-14)
    np.testing.assert_allclose(result['covariance'], [[reference]], rtol=1e-13)
    for level, interval in result['intervals'].items():
        radius = norm.ppf((1+level)/2)*np.sqrt(reference)
        np.testing.assert_allclose([interval['lower'][0], interval['upper'][0]],
                                  [a*b-radius, a*b+radius])
    assert set(result['intervals']) == {.95}
    both = delta_method_hac_intervals([a*b], quarterly, [[b, a]], hac_lags=1,
                                      confidence_levels=(.8, .95))
    np.testing.assert_array_equal(both['intervals'][.95]['lower'],
                                  result['intervals'][.95]['lower'])
    np.testing.assert_array_equal(both['intervals'][.95]['upper'],
                                  result['intervals'][.95]['upper'])
    assert both['intervals'][.95]['lower'][0] < both['intervals'][.8]['lower'][0]
    return result


def compare_dependence():
    """How does the uncertainty change if the same issuer reappears months later?"""
    # Contributions to two fitted loadings in hundredths of a loading unit.
    scores = pd.DataFrame([[2, 1], [-1, 1], [1, 1], [-2, -3]], columns=["Equity", "Credit"]) / 100
    dates = pd.Series(pd.to_datetime(["2024-01-31", "2024-01-31", "2024-03-31", "2024-04-30"]))
    issuers = pd.Series(["A", "B", "A", "B"])
    calendar = estimate_influence_covariance(scores, dates=dates, frequency="ME", hac_lags=1)
    clustered = estimate_influence_covariance(scores, groups=issuers)

    # January sums both issuers. February breaks the lag-one link to March.
    monthly = np.array([[1, 2], [0, 0], [1, 1], [-2, -3]]) / 100
    kernel = np.eye(4) + .5 * (np.eye(4, k=1) + np.eye(4, k=-1))
    np.testing.assert_allclose(calendar, monthly.T @ kernel @ monthly)
    by_issuer = np.array([[3, 2], [-3, -2]]) / 100
    np.testing.assert_allclose(clustered, by_issuer.T @ by_issuer)
    print("Standard errors from the same four contributions")
    print(pd.DataFrame({"Calendar": np.sqrt(np.diag(calendar)),
                        "Issuer": np.sqrt(np.diag(clustered))}, index=scores.columns).round(4))
    print("Issuer A's January and March Equity contributions reinforce each other within A.")


class Locals(Enum):
    WEIGHTED_INFERENCE = 1


def run_local(local: Locals):
    if local is not Locals.WEIGHTED_INFERENCE:
        raise ValueError(f'Unknown local case: {local}')
    compare_dependence()
    check_joint_hac_targets()
    check_scalar_intervals()
    check_joint_region()
    compare_standard_errors()
    run_example()
    print('Classical/HC/HAC, weighted regression, mean and calibration checks passed.')


if __name__ == '__main__':
    run_local(local=Locals.WEIGHTED_INFERENCE)
