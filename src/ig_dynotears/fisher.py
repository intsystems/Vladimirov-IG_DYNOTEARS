from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def gaussian_fisher_weights(
    X_cur: FloatArray,
    Y_lag: FloatArray,
    sigma2: FloatArray,
    eps: float = 1e-12,
) -> tuple[FloatArray, FloatArray]:
    """Fisher-aware L1 weights for Gaussian conditional models."""
    X_cur = np.asarray(X_cur, dtype=float)
    Y_lag = np.asarray(Y_lag, dtype=float)
    sigma2 = np.maximum(np.asarray(sigma2, dtype=float), eps)
    omega_w = np.sqrt(np.mean(X_cur**2, axis=0)[:, None] / sigma2[None, :] + eps)
    omega_b = np.sqrt(np.mean(Y_lag**2, axis=0)[:, None] / sigma2[None, :] + eps)
    np.fill_diagonal(omega_w, 0.0)
    return omega_w, omega_b


def gaussian_edge_strength(
    X_cur: FloatArray,
    Y_lag: FloatArray,
    W: FloatArray,
    B: FloatArray,
    sigma2: FloatArray,
    max_lag: int,
    eps: float = 1e-12,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Compute Fisher-scaled contemporaneous and lagged edge strengths."""
    X_cur = np.asarray(X_cur, dtype=float)
    Y_lag = np.asarray(Y_lag, dtype=float)
    W = np.asarray(W, dtype=float)
    B = np.asarray(B, dtype=float)
    sigma2 = np.maximum(np.asarray(sigma2, dtype=float), eps)
    d = W.shape[0]
    A = B.reshape(max_lag, d, d)

    es0 = np.zeros((d, d), dtype=float)
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            es0[i, j] = np.sqrt(np.mean((W[i, j] * X_cur[:, i]) ** 2 / sigma2[j]))

    es_lag = np.zeros((max_lag, d, d), dtype=float)
    for lag in range(max_lag):
        block = Y_lag[:, lag * d : (lag + 1) * d]
        for i in range(d):
            for j in range(d):
                # self-lag edges are allowed; users/metrics can drop them if needed.
                es_lag[lag, i, j] = np.sqrt(
                    np.mean((A[lag, i, j] * block[:, i]) ** 2 / sigma2[j])
                )

    summary_score = np.maximum(np.abs(W), np.max(np.abs(A), axis=0))
    summary_fisher_score = np.maximum(es0, np.max(es_lag, axis=0))
    np.fill_diagonal(summary_score, 0.0)
    np.fill_diagonal(summary_fisher_score, 0.0)
    return es0, es_lag, summary_score, summary_fisher_score
