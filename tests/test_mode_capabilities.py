"""The private mode-capability table states the documented mode families.

Validation, preparation, dispatch and both selectors read this one table, so a wrong entry
would change several behaviours at once. The expected families are written out here from the
estimator documentation rather than derived from the table.
"""

from pathlib import Path

import pandas as pd
import pytest

from factorlasso import LassoModel, LassoModelType as T
from factorlasso.linear_model._types import (
    _MODE_SPECS, _MODES_WITHOUT_SIGN_CONSTRAINTS, _UNKNOWN_MODE, _mode_spec,
)


def _family(predicate):
    """Modes whose capability record satisfies ``predicate``, in enum order."""
    return [mode for mode in T if predicate(_mode_spec(mode))]


def test_every_mode_has_one_record():
    """No mode falls back to the unknown-mode record."""
    assert set(_MODE_SPECS) == set(T)
    assert _mode_spec("not a mode") is _UNKNOWN_MODE


def test_documented_families():
    """Grouping, solver, geometry, constraints, external partitions and paths."""
    assert _family(lambda s: s.grouping == "user") == [
        T.GROUP_LASSO, T.COOPERATIVE_GROUP_LASSO]
    assert _family(lambda s: s.grouping == "discovered") == [
        T.HIERARCHICAL_CLUSTER_GROUP_LASSO, T.FACTOR_CLUSTER_GROUP_LASSO,
        T.COOPERATIVE_CLUSTER_GROUP_LASSO]
    assert _family(lambda s: s.solver == "group") == [
        T.GROUP_LASSO, T.HIERARCHICAL_CLUSTER_GROUP_LASSO, T.FACTOR_CLUSTER_GROUP_LASSO]
    assert _family(lambda s: s.solver == "ridge") == [T.RIDGE]
    assert _mode_spec(T.RIDGE).grouping == "none"
    assert _family(lambda s: s.block_mode == "cluster_factor") == [
        T.FACTOR_CLUSTER_GROUP_LASSO]
    assert _family(lambda s: s.external_clusters) == [
        T.HIERARCHICAL_CLUSTER_GROUP_LASSO, T.FACTOR_CLUSTER_GROUP_LASSO]
    assert _family(lambda s: s.lambda_path) == [
        T.GROUP_LASSO, T.HIERARCHICAL_CLUSTER_GROUP_LASSO, T.FACTOR_CLUSTER_GROUP_LASSO]
    assert _family(lambda s: s.single_response_lasso) == _family(lambda s: s.lambda_path)
    assert list(_MODES_WITHOUT_SIGN_CONSTRAINTS) == [
        T.UNILASSO, T.COOPERATIVE_GROUP_LASSO, T.COOPERATIVE_CLUSTER_GROUP_LASSO, T.RIDGE]


def test_model_guide_matches_modes_and_prior_validation():
    """Check every row of the public guide against metadata and real constructor behaviour."""
    root = Path(__file__).resolve().parents[1] / "src" / "factorlasso"
    if not root.is_dir():
        pytest.skip("source guides are checked in the repository")
    guide = (root / "linear_model" / "README.md").read_text(encoding="utf-8")
    table = guide.split("| `LassoModelType` |", 1)[1].split("\n\n", 1)[0]
    rows = [line.strip("|").split("|") for line in table.splitlines()[2:]]
    assert sorted(row[0].split("`")[1] for row in rows) == sorted(mode.name for mode in T)
    for row in rows:
        name, penalty, groups, constraints, prior, shared = (cell.strip() for cell in row)
        mode = T[name.split("`")[1]]
        spec = _MODE_SPECS[mode]
        assert groups == {"user": "Supply `group_data`", "none": "None",
                          "discovered": ("Discover or pass `external_clusters` to fit"
                                         if spec.external_clusters else "Discover")}[spec.grouping]
        if spec.block_mode:
            assert penalty == {"row": "Penalise each response row",
                               "cluster_factor": "Select a factor jointly across a cluster"
                               }[spec.block_mode]
        assert constraints == ("Yes" if spec.hard_constraints else "No")
        assert shared == ("Yes" if spec.lambda_path else "No")
        config = dict(model_type=mode)
        if spec.grouping == "user":
            config["group_data"] = pd.Series([0, 0])
        LassoModel(**config)
        for target in (dict(apply_ols_prior=True), dict(factors_beta_prior=pd.DataFrame([[0.2]]))):
            if prior == "Yes":
                LassoModel(**config, **target)
            else:
                assert prior == ("Zero only" if mode == T.RIDGE else "No")
                with pytest.raises(ValueError, match="not supported"):
                    LassoModel(**config, **target)
