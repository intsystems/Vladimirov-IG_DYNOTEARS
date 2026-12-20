from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass
class Standardizer:
    """Column-wise standardizer that supports 2D and 3D time-series arrays."""

    mean_: FloatArray | None = None
    scale_: FloatArray | None = None
    eps: float = 1e-12

    def fit(self, X: FloatArray) -> "Standardizer":
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 2:
            flat = arr
        elif arr.ndim == 3:
            flat = arr.reshape(-1, arr.shape[-1])
        else:
            raise ValueError("Expected X with shape (T,d) or (N,T,d).")
        self.mean_ = np.nanmean(flat, axis=0)
        self.scale_ = np.nanstd(flat, axis=0)
        self.scale_ = np.where(self.scale_ < self.eps, 1.0, self.scale_)
        return self

    def transform(self, X: FloatArray) -> FloatArray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit must be called before transform.")
        arr = np.asarray(X, dtype=float)
        return (arr - self.mean_) / self.scale_

    def fit_transform(self, X: FloatArray) -> FloatArray:
        return self.fit(X).transform(X)


def as_trajectory_array(X: FloatArray) -> FloatArray:
    """Return X as shape (N,T,d) without copying when possible."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 2:
        return arr[None, :, :]
    if arr.ndim == 3:
        return arr
    raise ValueError("Expected X with shape (T,d) or (N,T,d).")


def build_lagged_matrices(
    X: FloatArray,
    max_lag: int,
    C: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray | None, dict[str, object]]:
    """Build current and lagged matrices for DYNOTEARS.

    Parameters
    ----------
    X:
        Time series with shape ``(T,d)`` or multiple trajectories ``(N,T,d)``.
    max_lag:
        Maximum lag L. Lagged design order is ``[lag1 variables, lag2 variables, ...]``.
    C:
        Optional context with shape ``(T,q)`` or ``(N,T,q)``. Context is aligned to current
        slice ``X_t`` and is never lag-expanded.

    Returns
    -------
    X_cur:
        Shape ``(n,d)``.
    Y_lag:
        Shape ``(n,d*L)``.
    C_cur:
        Shape ``(n,q)`` or ``None``.
    metadata:
        Row-to-trajectory/time bookkeeping.
    """
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1.")
    X3 = as_trajectory_array(np.asarray(X, dtype=float))
    n_traj, T, d = X3.shape
    C3: FloatArray | None = None
    if C is not None:
        Carr = np.asarray(C, dtype=float)
        if Carr.ndim == 2:
            C3 = Carr[None, :, :]
        elif Carr.ndim == 3:
            C3 = Carr
        else:
            raise ValueError("Expected C with shape (T,q) or (N,T,q).")
        if C3.shape[0] != n_traj or C3.shape[1] != T:
            raise ValueError("C must match X in trajectory and time dimensions.")

    cur_rows: list[FloatArray] = []
    lag_rows: list[FloatArray] = []
    ctx_rows: list[FloatArray] = []
    row_traj: list[int] = []
    row_time: list[int] = []
    for n in range(n_traj):
        if T <= max_lag:
            continue
        for t in range(max_lag, T):
            cur_rows.append(X3[n, t])
            lag_rows.append(np.concatenate([X3[n, t - lag] for lag in range(1, max_lag + 1)]))
            if C3 is not None:
                ctx_rows.append(C3[n, t])
            row_traj.append(n)
            row_time.append(t)
    if not cur_rows:
        raise ValueError("Time series is too short for the requested max_lag.")

    X_cur = np.asarray(cur_rows, dtype=float)
    Y_lag = np.asarray(lag_rows, dtype=float)
    C_cur = np.asarray(ctx_rows, dtype=float) if C3 is not None else None
    metadata: dict[str, object] = {
        "n_trajectories": int(n_traj),
        "T": int(T),
        "d": int(d),
        "max_lag": int(max_lag),
        "row_trajectory": np.asarray(row_traj, dtype=int),
        "row_time": np.asarray(row_time, dtype=int),
    }
    return X_cur, Y_lag, C_cur, metadata


def fill_missing_causal(X: FloatArray, policy: str = "ffill") -> FloatArray:
    """Simple causal missing-value handling for benchmark adapters."""
    arr = np.asarray(X, dtype=float)
    if not np.isnan(arr).any():
        return arr.copy()
    policy_norm = str(policy).lower()
    if policy_norm in {"none", "error"}:
        raise ValueError("Input contains NaNs and missing policy is 'none'.")
    if policy_norm == "drop_rows":
        if arr.ndim != 2:
            raise ValueError("drop_rows policy expects a 2D array.")
        return arr[~np.any(np.isnan(arr), axis=1)]
    if policy_norm not in {"ffill", "causal_ffill", "forward_fill"}:
        raise ValueError(f"Unknown missing policy: {policy}")
    if arr.ndim == 2:
        arr3 = arr[None, :, :]
        squeeze = True
    elif arr.ndim == 3:
        arr3 = arr.copy()
        squeeze = False
    else:
        raise ValueError("Expected array with shape (T,d) or (N,T,d).")
    out = arr3.copy()
    for n in range(out.shape[0]):
        last = np.zeros(out.shape[2], dtype=float)
        seen = np.zeros(out.shape[2], dtype=bool)
        for t in range(out.shape[1]):
            row = out[n, t]
            missing = np.isnan(row)
            row[missing & seen] = last[missing & seen]
            row[missing & ~seen] = 0.0
            observed = ~np.isnan(row)
            last[observed] = row[observed]
            seen[observed] = True
    return out[0] if squeeze else out
