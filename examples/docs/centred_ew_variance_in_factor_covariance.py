"""
Worked example for ``docs/centred_ew_variance_in_factor_covariance.md``: variances that add up.
===============================================================================================

A factor covariance ``Sigma_y = beta Sigma_x beta' + D`` is assembled from fitted loadings. The
script shows which residual variance makes its diagonal reproduce the variance of each response.

1. We fit 200 exponentially weighted responses in two batches without a penalty. The three
   closed-form residual estimators of :class:`factorlasso.LassoModel` share the loadings and
   differ in the divisor. The centred estimator reproduces the response variance. The hat-trace
   estimator exceeds it by the residual share times ``h_s / (c - h_s)``.
2. A simulation of weighted least squares over four designs compares the mean residual and total
   variances with their closed-form conditional expectations.
3. A sparse panel is fitted with two lasso penalties. The gap between the assembled diagonal and
   the response variance equals twice the loadings times the covariance of factors and fitted
   errors, and that term is proportional to the penalty.

Every number quoted in the article is asserted here against a reference computed a different way:
the fitted variances against pandas and plain NumPy, the hat-trace excess against its closed
form, the simulated means against conditional expectations, the former-convention multiplier
against the ratio of two fitted estimators, and the closure of the penalised fit against the
covariance of factors and fitted errors.

Synthetic data, fixed seed, no network, no files written. Solver: CVXPY with CLARABEL.
"""

from enum import Enum

import numpy as np
import pandas as pd

import factorlasso as fl

SEED = 20261230
SPAN = 36                            # EWMA span in rows for the fitted panels
N_ROWS = 360                         # rows of history, ten spans
N_FACTORS = 4
N_RESPONSES = 200                    # responses that share one factor panel
RESPONSE_BATCH_SIZE = 100
INTERCEPT = 0.2
LOADING = 0.4                        # every loading of the dense panels
ESTIMATORS = ["in_sample_mse", "weighted_hat_trace", "centred"]
DESIGNS = [(36, 360, 4), (36, 360, 8), (12, 120, 4), (12, 120, 8)]    # span, rows, factors
N_PANELS = 4000                      # simulated panels per design
CHUNK = 500                          # panels simulated at a time
SPARSE_FACTORS = 6
SPARSE_RESPONSES = 36
PENALTIES = [1e-5, 1e-2]             # reg_lambda: the package default and a heavy penalty


def ew_weights(n_rows: int, span: float) -> np.ndarray:
    """Weights ``decay**(T - t)`` with ``decay = 1 - 2 / (span + 1)``, oldest row first."""
    decay = 1.0 - 2.0 / (span + 1.0)
    return decay ** np.arange(n_rows - 1, -1, -1)


def running_mean_level(span: float, n_terms: int = 4000) -> float:
    """Long-run variance of ``x_t - m_t`` for unit-variance IID rows and a running EW mean."""
    decay = 1.0 - 2.0 / (span + 1.0)
    coefficients = np.concatenate(([decay], -(1.0 - decay) * decay ** np.arange(1, n_terms)))
    return float(coefficients @ coefficients)


def centred_products(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted cross-products of the columns of ``a`` and ``b`` about their weighted means."""
    mass = w.sum()
    return ((a - (w @ a) / mass) * w[:, None]).T @ (b - (w @ b) / mass)


def slope_weight(x: np.ndarray, w: np.ndarray) -> float:
    """Weight ``h_s = tr[(Xc' W Xc)^-1 Xc' W^2 Xc]`` consumed by the fitted loadings."""
    xc = x - (w @ x) / w.sum()
    gram = (xc * w[:, None]).T @ xc
    return float(np.trace(np.linalg.solve(gram, (xc * (w * w)[:, None]).T @ xc)))


def hat_trace(x: np.ndarray, w: np.ndarray) -> float:
    """Weighted hat trace ``h`` of the design with an intercept and every factor."""
    design = np.column_stack((np.ones(len(x)), x))
    gram = (design * w[:, None]).T @ design
    return float(np.trace(np.linalg.solve(gram, (design * (w * w)[:, None]).T @ design)))


def sparse_loadings() -> np.ndarray:
    """Each response loads 0.8 on one factor and 0.4 on the next: 72 of 216 cells."""
    loadings = np.zeros((SPARSE_RESPONSES, SPARSE_FACTORS))
    rows = np.arange(SPARSE_RESPONSES)
    loadings[rows, rows % SPARSE_FACTORS] = 0.8
    loadings[rows, (rows + 1) % SPARSE_FACTORS] = 0.4
    return loadings


def make_panel(loadings: np.ndarray, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw standard Gaussian factors and responses ``INTERCEPT + x beta' + error``."""
    rng = np.random.default_rng(seed)
    n_responses, n_factors = loadings.shape
    index = pd.date_range("1997-01-31", periods=N_ROWS, freq="ME")
    x = pd.DataFrame(
        rng.standard_normal((N_ROWS, n_factors)),
        index=index,
        columns=[f"factor_{i + 1}" for i in range(n_factors)],
    )
    errors = rng.standard_normal((N_ROWS, n_responses))            # unit error variance
    y = pd.DataFrame(
        INTERCEPT + x.to_numpy() @ loadings.T + errors,
        index=index,
        columns=[f"asset_{i + 1:03d}" for i in range(n_responses)],
    )
    return x, y


def fit_model(
    x: pd.DataFrame, y: pd.DataFrame, reg_lambda: float, estimator: str
) -> fl.LassoModel:
    """Fit the exponentially weighted lasso with the requested residual variance estimator."""
    model = fl.LassoModel(
        model_type=fl.LassoModelType.LASSO,
        reg_lambda=reg_lambda,
        span=SPAN,
        demean=True,
        warmup_period=None,
        residual_variance_estimator=estimator,
    )
    return model.fit(x=x, y=y)


def assembled_variances(model: fl.LassoModel, x: pd.DataFrame) -> np.ndarray:
    """Diagonal of ``beta Sigma_x beta' + D`` assembled from the fitted parts."""
    x_covar = fl.compute_ewm_covar(x.to_numpy(), span=SPAN, mean_adj_type="ewma")
    covar_data = fl.CurrentFactorCovarData(
        x_covar=pd.DataFrame(x_covar, index=x.columns, columns=x.columns),
        y_betas=model.coef_,
        y_variances=pd.DataFrame(
            {"residual_var": model.estimation_result_.residual_var}, index=model.coef_.index
        ),
    )
    return np.diag(covar_data.get_y_covar().to_numpy())


def simulate_design(
    span: int, n_rows: int, n_factors: int, rng: np.random.Generator
) -> dict[str, float]:
    """Weighted least squares with an intercept: simulated and expected variances of one design.

    The expected values condition on the simulated factor panels. Given the factors, the fitted
    loadings carry ``h_s / c`` of the error variance into the systematic block and the weighted
    residual sum of squares has mean ``c - h_s``.
    """
    w = ew_weights(n_rows, span)
    mass = w.sum()
    divisor = mass - (w @ w) / mass                                # c = W - Q / W
    beta = np.full(n_factors, LOADING)
    truth = float(beta @ beta) + 1.0                               # unit factor and error variance
    draws = []
    for _ in range(N_PANELS // CHUNK):
        x = rng.standard_normal((CHUNK, n_rows, n_factors))
        y = INTERCEPT + x @ beta + rng.standard_normal((CHUNK, n_rows))
        xc = x - np.einsum("t,ptm->pm", w, x)[:, None, :] / mass
        yc = y - (y @ w)[:, None] / mass
        gram = np.einsum("ptm,t,ptk->pmk", xc, w, xc)
        moment = np.einsum("ptm,t,pt->pm", xc, w, yc)
        slopes = np.linalg.solve(gram, moment[:, :, None])[:, :, 0]
        rss = np.square(yc - np.einsum("ptm,pm->pt", xc, slopes)) @ w
        squared = np.einsum("ptm,t,ptk->pmk", xc, w * w, xc)
        h_s = np.trace(np.linalg.solve(gram, squared), axis1=1, axis2=2)
        systematic = np.einsum("pm,pmk,pk->p", slopes, gram, slopes) / divisor
        # the centred blocks add up to the centred variance of the response on every panel
        assert np.allclose(systematic + rss / divisor, np.square(yc) @ w / divisor)
        draws.append(np.column_stack((h_s, systematic, rss / divisor, rss / (divisor - h_s))))
    h_s, systematic, centred, hat = np.vstack(draws).T
    share = h_s.mean() / divisor
    root = np.sqrt(N_PANELS)
    return {
        "span": span,
        "rows": n_rows,
        "factors": n_factors,
        "absorbed_share": share,                                   # mean h_s / c
        "centred_residual": centred.mean(),
        "centred_residual_expected": 1.0 - share,
        "centred_residual_se": centred.std() / root,
        "hat_residual": hat.mean(),
        "hat_residual_expected": 1.0,
        "hat_residual_se": hat.std() / root,
        "centred_total_bias": (systematic + centred).mean() / truth - 1.0,
        "centred_total_bias_expected": 0.0,
        "centred_total_bias_se": (systematic + centred).std() / root / truth,
        "hat_total_bias": (systematic + hat).mean() / truth - 1.0,
        "hat_total_bias_expected": share / truth,
        "hat_total_bias_se": (systematic + hat).std() / root / truth,
    }


def penalty_study() -> pd.DataFrame:
    """Fit the sparse panel with each penalty and measure how the assembled diagonal closes."""
    x, y = make_panel(sparse_loadings(), seed=SEED + 1)
    w = ew_weights(N_ROWS, SPAN)
    divisor = w.sum() - (w @ w) / w.sum()
    rows = []
    for reg_lambda in PENALTIES:
        for estimator in ("centred", "weighted_hat_trace", "effective_dof"):
            model = fit_model(x, y, reg_lambda=reg_lambda, estimator=estimator)
            response_var = model.estimation_result_.response_var
            beta = model.coef_.to_numpy()
            errors = y.to_numpy() - x.to_numpy() @ beta.T
            # twice the loadings times the centred covariance of factors and fitted errors
            cross = 2.0 * np.sum(beta * centred_products(errors, x.to_numpy(), w), axis=1) / divisor
            closure = assembled_variances(model, x) / response_var
            rows.append({
                "reg_lambda": reg_lambda,
                "estimator": estimator,
                "nonzero_loadings": int((np.abs(beta) > 1e-8).sum()),
                "residual_var": model.estimation_result_.residual_var.mean(),
                "closure": closure.mean(),
                "cross_share": (cross / response_var).mean(),
                "closure_gap": np.abs(closure - 1.0 + cross / response_var).max(),
                "penalty_ratio": (cross * divisor / (2.0 * reg_lambda * np.abs(beta).sum(axis=1))),
            })
    return pd.DataFrame(rows)


class Locals(Enum):
    CENTRED_EW_VARIANCE = 1


def run_local(local: Locals) -> None:
    """Run the three parts and assert the numbers quoted in the article."""
    if local != Locals.CENTRED_EW_VARIANCE:
        raise ValueError(f"unknown case: {local!r}")

    # --- 1. One fit, three divisors ---
    x, y = make_panel(np.full((N_RESPONSES, N_FACTORS), LOADING), seed=SEED)
    w = ew_weights(N_ROWS, SPAN)
    mass = w.sum()
    divisor = mass - (w @ w) / mass                                # c = W - Q / W
    # ten spans of history reach the long-run values (s + 1) / 2 and (s^2 - 1) / (2 s)
    assert np.isclose(mass, (SPAN + 1.0) / 2.0)
    assert np.isclose(divisor, (SPAN**2 - 1.0) / (2.0 * SPAN))
    # The unpenalised loss separates by response. Keep every row in each fit and batch
    # columns to avoid a 32-bit index overflow in CVXPY 1.5.2 when it formats constraints.
    batches = [
        y.iloc[:, i:i + RESPONSE_BATCH_SIZE] for i in range(0, y.shape[1], RESPONSE_BATCH_SIZE)
    ]
    fits = {
        name: [fit_model(x, batch, reg_lambda=0.0, estimator=name) for batch in batches]
        for name in ESTIMATORS
    }
    coefficients = {
        name: pd.concat([model.coef_ for model in models]) for name, models in fits.items()
    }
    beta = coefficients["centred"].to_numpy()
    for frame in coefficients.values():
        assert frame.index.equals(y.columns)
        assert np.array_equal(frame.to_numpy(), beta)              # one fit under every estimator
    residual_var = {
        name: np.concatenate([model.estimation_result_.residual_var for model in models])
        for name, models in fits.items()
    }
    response_var = np.concatenate([
        model.estimation_result_.response_var for model in fits["centred"]
    ])
    closure = {
        name: np.concatenate([assembled_variances(model, x) for model in models]) / response_var
        for name, models in fits.items()
    }
    # the response variance and the factor covariance are the pandas EW estimates
    assert np.allclose(response_var, y.ewm(span=SPAN).var().iloc[-1])
    x_covar = fl.compute_ewm_covar(x.to_numpy(), span=SPAN, mean_adj_type="ewma")
    assert np.allclose(x_covar, x.ewm(span=SPAN).cov().loc[x.index[-1]])
    # the two divisors, recomputed in NumPy from the fitted errors
    errors = y.to_numpy() - x.to_numpy() @ beta.T
    rss = np.diag(centred_products(errors, errors, w))
    h = hat_trace(x.to_numpy(), w)
    h_s = slope_weight(x.to_numpy(), w)
    assert np.isclose(h, (w @ w) / mass + h_s)                     # intercept part plus slope part
    assert np.allclose(residual_var["centred"], rss / divisor)
    assert np.allclose(residual_var["weighted_hat_trace"], rss / (mass - h))
    # centred blocks add up to the response variance; the hat trace adds the absorbed noise twice
    assert np.allclose(closure["centred"], 1.0, atol=1e-6)
    residual_share = residual_var["centred"] / response_var
    assert np.allclose(closure["weighted_hat_trace"] - 1.0, residual_share * h_s / (divisor - h_s))
    assert (closure["weighted_hat_trace"] > 1.0).all()
    # the mean square of the prepared regression sits at the former running-mean level
    multipliers = {span: span * (span + 1.0) / (span - 1.0) ** 2 for span in (12, 36, 52)}
    for span, multiplier in multipliers.items():
        assert np.isclose(1.0 / running_mean_level(span), multiplier)
    assert np.allclose(list(multipliers.values()), [1.289, 1.087, 1.060], atol=1e-3)
    volatility_effects = [np.sqrt(multiplier) - 1.0 for multiplier in multipliers.values()]
    assert np.allclose(volatility_effects, [0.135, 0.043, 0.029], atol=1e-3)
    former_ratio = np.median(residual_var["centred"] / residual_var["in_sample_mse"])
    assert np.isclose(former_ratio, multipliers[SPAN], rtol=0.01)
    summary = pd.DataFrame({
        "residual_var": {name: residual_var[name].mean() for name in ESTIMATORS},
        "closure": {name: closure[name].mean() for name in ESTIMATORS},
    })
    assert np.isclose(summary.loc["weighted_hat_trace", "residual_var"], 1.0, atol=0.03)
    assert np.isclose(summary.loc["centred", "residual_var"], 1.0 - h_s / divisor, atol=0.03)

    # --- 2. Expected variances over four designs ---
    rng = np.random.default_rng(SEED + 2)
    study = pd.DataFrame([simulate_design(*design, rng=rng) for design in DESIGNS])
    for name in ("centred_residual", "hat_residual", "centred_total_bias", "hat_total_bias"):
        error = (study[name] - study[f"{name}_expected"]).abs()
        assert (error < 4.0 * study[f"{name}_se"]).all(), name
    assert (study["hat_total_bias_expected"] > 0.05).all()
    assert (study["absorbed_share"] < study["factors"] / (study["span"] - 1.0)).all()

    # --- 3. A lasso penalty leaves a cross term that no residual divisor returns ---
    penalised = penalty_study()
    centred_rows = penalised[penalised["estimator"] == "centred"]
    assert (centred_rows["closure_gap"] < 1e-6).all()              # closure = 1 - cross term
    heavy = penalised[penalised["reg_lambda"] == PENALTIES[-1]]
    ratios = np.concatenate(heavy["penalty_ratio"].to_list())
    assert np.ptp(ratios) < 1e-3 * ratios.mean()                   # cross term = constant * penalty
    table = penalised.drop(columns=["closure_gap", "penalty_ratio"]).set_index(
        ["reg_lambda", "estimator"]
    )
    light_closure = table.loc[PENALTIES[0], "closure"]
    heavy_closure = table.loc[PENALTIES[-1], "closure"]
    assert abs(light_closure["centred"] - 1.0) < 1e-3
    assert light_closure["weighted_hat_trace"] > 1.05 and light_closure["effective_dof"] > 1.05
    assert heavy_closure["centred"] < 0.95
    assert (table["cross_share"] > 0.0).all()

    print(f"One panel: span {SPAN}, {N_ROWS} rows, {N_FACTORS} factors, {N_RESPONSES} responses")
    print(f"  W {mass:.3f}, c {divisor:.3f}, h {h:.3f}, h_s {h_s:.3f}, h_s / c {h_s / divisor:.4f},"
          f" h_s / (c - h_s) {h_s / (divisor - h_s):.4f}")
    print(f"  median centred / in_sample_mse {former_ratio:.4f}, multipliers by span "
          + ", ".join(f"{span}: {value:.4f}" for span, value in multipliers.items()))
    print(summary.round(4).to_string())
    print(f"Expected and simulated variances, {N_PANELS} panels per design")
    print(study.round(4).T.to_string())
    print(f"Sparse panel: {SPARSE_RESPONSES} responses, {SPARSE_FACTORS} factors,"
          f" penalty ratio {ratios.mean():.3f}")
    print(table.round(4).to_string())


if __name__ == '__main__':
    run_local(local=Locals.CENTRED_EW_VARIANCE)
