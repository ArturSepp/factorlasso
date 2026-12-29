"""Conditional residual degrees of freedom for adaptive, multi-output fits."""

import warnings

import numpy as np
import pandas as pd


def _dispersion_update(value, mean, draw, weights):
    """Update a running mean and return this draw's weighted Welford increment."""
    delta = value - mean
    mean += delta / draw
    return ((draw - 1) / draw) * np.sum(weights * delta**2, axis=0)


def bootstrap_residual_variance(model, external):
    """Estimate noise loss from the dispersion of jointly refitted residual panels.

    The normalized residual divisor is 1 - 2 C + V, where C and V are the
    weighted noise/fit covariance and fit variance relative to noise energy.
    Compute it as a ratio of sums of squares to avoid cancellation. Centering
    across draws removes the bootstrap mean error from the divisor. It does
    not remove shrinkage bias from the observed residuals.
    """
    x, y = model.x_, model.y_
    factors, observed = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
    t, n = observed.shape
    complete = np.isfinite(factors).all(axis=1)
    valid = complete[:, None] & np.isfinite(observed)
    beta = model.coef_.to_numpy()
    available = np.isfinite(beta).all(axis=1)
    if model.warmup_period is not None:
        available &= y.count().to_numpy() >= model.warmup_period
    span = model.effective_span_
    age = np.arange(t - 1, -1, -1)
    decay = 1.0 if span is None else 1.0 - 2.0 / (span + 1.0)
    weights = valid * (decay**age)[:, None]
    mass = weights.sum(axis=0)
    weights /= np.where(mass > 0, mass, 1)
    intercept = int(model.demean)
    available &= (weights > 0).sum(axis=0) > intercept
    result = np.full(n, np.nan)
    fraction = np.full(n, np.nan)
    if not available.any():
        return result, fraction

    # Condition on incomplete factor rows. Keep their original responses in
    # every refit, preserving the solver's mask and recursive demeaning.
    design = np.where(complete[:, None], factors, 0)
    fitted = design @ np.nan_to_num(beta).T
    errors = np.where(valid, observed - fitted, 0)
    if intercept:
        fitted += np.sum(weights * errors, axis=0)
        errors = np.where(valid, observed - fitted, 0)
    raw = np.sum(weights * errors**2, axis=0)

    # Estimate the joint innovation covariance on this history alone. A Gram
    # matrix of zero-padded residuals stays PSD even with unequal histories.
    count = valid.sum(axis=0)
    pilot = errors.copy()
    if intercept:
        pilot -= valid * (errors.sum(axis=0) / np.maximum(count, 1))
    pilot /= np.sqrt(np.maximum(count - intercept, 1))
    root = np.linalg.qr(pilot, mode="r") if t > n else pilot
    rng = np.random.default_rng(model.edf_seed)
    noise_mean, error_mean = np.zeros_like(errors), np.zeros_like(errors)
    noise_ss, error_ss = np.zeros(n), np.zeros(n)
    clusters, linkage, cutoff = external
    for draw in range(1, model.edf_draws + 1):
        innovation = rng.standard_normal((t, len(root))) @ root
        response = np.where(valid, fitted + innovation, observed)
        replica = model.copy(kwargs={"residual_variance_estimator": "in_sample_mse"})
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"factorlasso: .* assets had fewer than warmup_period="
            )
            replica.fit(
                x, pd.DataFrame(response, index=y.index, columns=y.columns),
                span=span, cluster_correlation_span=model.effective_cluster_correlation_span_,
                external_clusters=clusters, external_linkage=linkage, external_cutoff=cutoff,
            )
        residual = np.where(valid, response - design @ replica.coef_.to_numpy().T, 0)
        if intercept:
            residual -= np.sum(weights * residual, axis=0)
        noise_ss += _dispersion_update(innovation, noise_mean, draw, weights)
        error_ss += _dispersion_update(residual, error_mean, draw, weights)

    identified = (available & (noise_ss > 0) & np.isfinite(noise_ss)
                  & (error_ss > 0) & np.isfinite(error_ss))
    fraction[identified] = error_ss[identified] / noise_ss[identified]
    result[identified] = raw[identified] * (noise_ss[identified] / error_ss[identified])
    return result, fraction
