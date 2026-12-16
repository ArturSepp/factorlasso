"""Shared validation and provenance for labelled covariance exports."""
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json

import numpy as np
import pandas as pd


def _observations(index):
    """Describe observed timestamps only. An undated design has no inferred vintage."""
    if not isinstance(index, pd.DatetimeIndex):
        return {}
    if index.hasnans or index.tz is not None:
        raise ValueError("expected known unzoned observation dates")
    return dict(window_start=index.min().isoformat(), last_observation=index.max().isoformat())


def _digest(*parts):
    h = sha256()
    for x in parts:
        if isinstance(x, (pd.DataFrame, pd.Series)):
            if isinstance(x, pd.DataFrame):
                h.update(_digest(list(x.columns)).encode())
            h.update(pd.util.hash_pandas_object(x, index=True).values.tobytes())
        else:
            h.update(json.dumps(x, sort_keys=True, default=str, allow_nan=False).encode())
        h.update(b"\x00")
    return h.hexdigest()


def _checked(values, labels):
    matrix = np.asarray(values, dtype=float)
    if (matrix.shape != (len(labels), len(labels)) or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12)):
        raise ValueError("covariance must be finite, square and symmetric")
    smallest = float(np.linalg.eigvalsh(matrix).min())
    if smallest < -1e-12 or (matrix.diagonal() < 0).any():
        raise ValueError(f"covariance is not positive semidefinite (minimum {smallest:g})")
    return smallest


@lru_cache(maxsize=1)
def _provider_version():
    return version("factorlasso")


def _matrix_sha256(values):
    return sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def _release(values, labels, **details):
    smallest = _checked(values, labels)
    result = pd.DataFrame(np.array(values, dtype=float, copy=True), index=labels, columns=labels)
    details.update(provider_version=_provider_version(), status="ready", validated=True,
                   min_eigenvalue=smallest, order=list(labels), warmup_status="ready")
    details["matrix_sha256"] = _matrix_sha256(result)
    details["result_id"] = _digest(result, details)
    result.attrs.update(details)
    return result
