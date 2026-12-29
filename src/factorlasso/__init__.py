"""
factorlasso — Sparse factor model estimation with constrained LASSO
===================================================================

Estimate sparse multi-output regression coefficients with sign
constraints, prior-centered regularisation, and hierarchical group
structure, then assemble consistent factor covariance matrices. The
group penalty is offered in two modes: a row-grouped penalty
(``HIERARCHICAL_CLUSTER_GROUP_LASSO``, HCGL) that groups each asset's factor
loadings, and a cluster-by-factor block penalty
(``FACTOR_CLUSTER_GROUP_LASSO``, FCGL) that groups the loadings of a
cluster's assets on each factor.

Quick start
-----------
>>> from factorlasso import LassoModel, LassoModelType
>>> model = LassoModel(model_type=LassoModelType.LASSO, reg_lambda=1e-4)
>>> model.fit(x=X, y=Y)

Cross-validated regularisation
------------------------------
>>> from factorlasso import LassoModelCV
>>> cv = LassoModelCV(n_splits=5).fit(x=X, y=Y)
>>> cv.best_lambda_
1e-4

Residual validation
-------------------
A sparse factor model asserts that the residual covariance is diagonal. Nothing
in the estimation enforces the assertion, so test it.

>>> from factorlasso import LassoModelDiagonalityCV, diagnose_residuals
>>> sel = LassoModelDiagonalityCV(n_splits=5).fit(x=X, y=Y)
>>> sel.passed_           # do held-out residuals look diagonal?
False
>>> sel.missing_factors_  # the components the factor set does not carry

Full pipeline
-------------
>>> from factorlasso import LassoModel, CurrentFactorCovarData, VarianceColumns

Citation
--------
If you use factorlasso in academic work, please cite the software paper
and the methodology paper; see ``CITATION.cff`` or the README for the
BibTeX entries.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from factorlasso.linear_model._bootstrap import FactorBootstrapResult, bootstrap_factor_betas
from factorlasso.linear_model._test_inversion import (
    FactorTestInversion, FactorTestInversionResult, TestInversionCalibration,
    calibrate_inversion_tests,
)

from factorlasso.cluster import (
    ClusterCorrelationTransform,
    ClusterCorrelationTransformResult,
    ClusterSmootherType,
    ClusterStabilityStatistics,
    DependenceMeasure,
    DistanceTransform,
    PartitionBonusCalibration,
    RollingClusterData,
    StabilityPoolingType,
    apply_cluster_correlation_transform,
    apply_partition_distance_bonus,
    calibrate_partition_bonus,
    compute_cluster_stability_statistics,
    compute_clusters_from_corr_matrix,
    compute_co_association_panel,
    compute_dependence_matrix,
    compute_gerber_matrix,
    compute_rolling_smoothed_clusters,
    get_clusters_by_freq,
    get_cutoffs_by_freq,
    get_linkage_array,
    get_linkages_by_freq,
    remove_first_principal_component,
    score_with_stability_pooled_clusters,
    smooth_similarity_ewma,
)
from factorlasso.covariance import (
    CovarianceRequest, CovariancePath, estimate_rolling_factor_covariance,
    estimate_sample_covariance, estimate_covariance_scenarios,
    CurrentFactorCovarData,
    ResidualCorrelationData,
    ResidualType,
    RollingFactorCovarData,
    VarianceColumns,
    estimate_residual_correlation,
)
from factorlasso.diagnostics import (
    ResidualDiagnostics,
    RiskClusterReport,
    Sparsity,
    TaxonomyConfig,
    analyze_cluster_lineage,
    diagnose_residuals,
    effective_sparsity,
    marchenko_pastur_edge,
    missing_factor_components,
    null_threshold,
    partition_variance_share,
    raw_offdiagonal_mass,
    residual_correlation,
    run_cluster_lineage_report,
    suggest_tolerance,
)
from factorlasso.linear_model import (
    GroupPenalty, LossNormalization, ResidualVarianceEstimator,
    PooledLoadingShrinkageResult, fit_pooled_loading_shrinkage,
    LassoEstimationResult,
    LassoModel,
    LassoModelType,
    LassoNowcastResult,
    solve_cooperative_group_lasso_cvx_problem,
    solve_group_lasso_cvx_problem,
    solve_group_lasso_path,
    solve_lasso_cvx_problem,
    solve_unilasso_cvx_problem,
)
from factorlasso.model_selection import LassoModelCV, LassoModelDiagonalityCV
from factorlasso.inference import (
    PooledSignGateResult, compute_pooled_sign_gate, compute_sign_guided_gate,
    RaggedPooledSignGateResult, compute_ragged_pooled_sign_gate,
    ConditionalGaussianGeometry, GaussianSignGateRisk,
    compute_conditional_gaussian_geometry, gaussian_sign_gate_risk,
    estimate_influence_covariance,
    aggregate_influence_calendar, compute_hac_covariance, delta_method_hac_intervals,
    calibrate_covariance_moments,
    HierarchicalMeanPosterior, pool_gaussian_means,
    joint_wls_gaussian_region,
    quadratic_scalar_confidence_summary, positive_part_confidence_summary,
    compute_weighted_mean_hac_geometry, gaussian_quadratic_quantile, weighted_mean_hac_expectation,
    quadratic_confidence_summary, linear_confidence_intervals, bootstrap_weighted_means,
    Ar1Interval, LinearHacGeometry, WlsHacStatistics, compute_ar1_interval,
    compute_wls_hac_geometry, compute_wls_hac_statistics, gaussian_critical_value,
)
from factorlasso.priors import (
    AutoSignMethod, SignVariance, PriorBoundCentre, PriorBoundScope, BudgetRule,
    Ar1PriorInterval,
    ExpertPriorResolution,
    GaussianDominanceInformation,
    PriorHacGeometry,
    compute_ar1_prior_interval,
    compute_expert_prior_statistics,
    compute_prior_hac_geometry,
    derive_sign_constraints,
    gaussian_dominance_information,
    gaussian_prior_critical_value,
    map_expert_factor_priors,
    two_factor_limit_risk,
    two_factor_minimax_radius,
    validate_cluster_signs,
)
from factorlasso.utils import (
    UnidentifiedPolicy,
    compute_ewm,
    compute_ewm_covar,
    compute_expanding_power,
    get_x_y_np,
    set_group_loadings,
)
from factorlasso.covariance import (
    calibrate_alpha_uncertainty,
    AlphaUncertainty, estimate_alpha_uncertainty, gaussian_quadratic_summary,
    sample_gaussian_estimates,
)


try:
    __version__ = _pkg_version("factorlasso")
except PackageNotFoundError:  # pragma: no cover - editable install before metadata exists
    __version__ = "0.0.0+unknown"

__all__ = [
    "PooledLoadingShrinkageResult", "fit_pooled_loading_shrinkage",
    "PooledSignGateResult", "compute_pooled_sign_gate", "compute_sign_guided_gate",
    "RaggedPooledSignGateResult", "compute_ragged_pooled_sign_gate",
    "ConditionalGaussianGeometry", "GaussianSignGateRisk",
    "compute_conditional_gaussian_geometry", "gaussian_sign_gate_risk",
    "FactorTestInversion",
    "FactorTestInversionResult",
    "TestInversionCalibration",
    "calibrate_inversion_tests",
    "FactorBootstrapResult",
    "bootstrap_factor_betas",
    "estimate_influence_covariance",
    "aggregate_influence_calendar", "compute_hac_covariance", "delta_method_hac_intervals",
    "calibrate_covariance_moments",
    "HierarchicalMeanPosterior", "pool_gaussian_means",
    "joint_wls_gaussian_region",
    "quadratic_scalar_confidence_summary", "positive_part_confidence_summary",
    "weighted_mean_hac_expectation",
    "compute_weighted_mean_hac_geometry", "gaussian_quadratic_quantile",
    "quadratic_confidence_summary", "linear_confidence_intervals", "bootstrap_weighted_means",
    "calibrate_alpha_uncertainty",
    "WlsHacStatistics", "compute_wls_hac_statistics", "LinearHacGeometry",
    "compute_wls_hac_geometry", "gaussian_critical_value", "Ar1Interval",
    "compute_ar1_interval",
    "AlphaUncertainty", "estimate_alpha_uncertainty", "gaussian_quadratic_summary",
    "sample_gaussian_estimates",
    # Core estimator
    "LassoModel",
    "LassoModelCV",
    "LassoModelType",
    "LassoEstimationResult",
    "LassoNowcastResult",
    "ClusterSmootherType",
    "ClusterStabilityStatistics",
    "StabilityPoolingType",
    "RollingClusterData",
    "PartitionBonusCalibration",
    "solve_lasso_cvx_problem",
    "solve_group_lasso_cvx_problem",
    "solve_group_lasso_path",
    "solve_cooperative_group_lasso_cvx_problem",
    "solve_unilasso_cvx_problem",
    "get_x_y_np",
    "ExpertPriorResolution",
    "map_expert_factor_priors",
    "compute_expert_prior_statistics",
    "PriorHacGeometry",
    "Ar1PriorInterval",
    "compute_prior_hac_geometry",
    "gaussian_prior_critical_value",
    "compute_ar1_prior_interval",
    "GaussianDominanceInformation",
    "gaussian_dominance_information",
    "two_factor_limit_risk",
    "two_factor_minimax_radius",
    # Factor covariance assembly
    "CovarianceRequest", "CovariancePath", "estimate_rolling_factor_covariance",
    "estimate_sample_covariance", "estimate_covariance_scenarios",
    "CurrentFactorCovarData",
    "ResidualType",
    "ResidualCorrelationData",
    "estimate_residual_correlation",
    "RollingFactorCovarData",
    "VarianceColumns",
    # Offline cluster lineage
    "RiskClusterReport",
    "TaxonomyConfig",
    "analyze_cluster_lineage",
    "run_cluster_lineage_report",
    # Dependence measures
    "DependenceMeasure",
    "compute_dependence_matrix",
    "compute_gerber_matrix",
    # Clustering utilities
    "ClusterCorrelationTransform",
    "ClusterCorrelationTransformResult",
    "DistanceTransform",
    "apply_cluster_correlation_transform",
    "compute_clusters_from_corr_matrix",
    "get_clusters_by_freq",
    "get_cutoffs_by_freq",
    "get_linkage_array",
    "get_linkages_by_freq",
    "remove_first_principal_component",
    "apply_partition_distance_bonus",
    "calibrate_partition_bonus",
    "compute_co_association_panel",
    "compute_cluster_stability_statistics",
    "compute_rolling_smoothed_clusters",
    "score_with_stability_pooled_clusters",
    "smooth_similarity_ewma",
    # EWMA / group-loading utilities
    "compute_ewm",
    "compute_ewm_covar",
    "compute_expanding_power",
    "set_group_loadings",
    # Sign-constraint derivation
    "derive_sign_constraints",
    "validate_cluster_signs",
    # Residual validation
    "LassoModelDiagonalityCV",
    "ResidualDiagnostics",
    "Sparsity",
    "diagnose_residuals",
    "effective_sparsity",
    "marchenko_pastur_edge",
    "missing_factor_components",
    "null_threshold",
    "raw_offdiagonal_mass",
    "residual_correlation",
    "suggest_tolerance",
    "partition_variance_share",
    "GroupPenalty",
    "LossNormalization",
    "ResidualVarianceEstimator",
    "AutoSignMethod",
    "SignVariance",
    "UnidentifiedPolicy",
    "PriorBoundCentre",
    "PriorBoundScope",
    "BudgetRule",
]
