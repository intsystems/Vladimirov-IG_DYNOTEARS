from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

FloatArray = NDArray[np.float64]


def acyclicity_constraint(W: FloatArray) -> float:
    """Smooth NOTEARS DAG constraint h(W) = tr(exp(W◦W)) - d.

    h(W) is exactly zero for a DAG adjacency matrix and positive for directed cycles.
    """
    W = np.asarray(W, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W must be a square matrix.")
    d = W.shape[0]
    return float(np.trace(expm(W * W)) - d)


def acyclicity_gradient(W: FloatArray) -> FloatArray:
    """Gradient of the NOTEARS acyclicity constraint with respect to W."""
    W = np.asarray(W, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W must be a square matrix.")
    E = expm(W * W)
    return E.T * (2.0 * W)
