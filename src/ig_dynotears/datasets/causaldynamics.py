from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _safe_case_name(path: Path) -> str:
    """Build a stable case name that avoids collisions across scenario folders."""
    parts = list(path.with_suffix("").parts)
    if len(parts) >= 3 and parts[-2] == "data":
        return f"{parts[-3]}__{parts[-1]}".replace("/", "__")
    return path.stem


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    X: FloatArray
    true_summary_adj: FloatArray | None = None
    true_lagged_adj: FloatArray | None = None
    variable_names: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _axis_for(dims: Iterable[str], candidates: tuple[str, ...]) -> int | None:
    for idx, dim in enumerate(dims):
        low = dim.lower()
        if any(token in low for token in candidates):
            return idx
    return None


def _reorder_time_series(values: FloatArray, dims: tuple[str, ...] | None) -> FloatArray:
    arr = np.asarray(values, dtype=float)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim > 3:
        # Common coupled-system case: keep the first channel/replicate dimension after squeeze.
        while arr.ndim > 3:
            arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"Cannot interpret CausalDynamics time_series shape {arr.shape}.")
    if dims is not None and len(dims) == 3:
        time_axis = _axis_for(dims, ("time", "step", "t"))
        sample_axis = _axis_for(dims, ("sample", "run", "traj", "instance", "graph"))
        node_axis = _axis_for(dims, ("node", "var", "dim", "channel", "x"))
        axes: list[int]
        if time_axis is not None and node_axis is not None:
            remaining = [i for i in range(3) if i not in {time_axis, node_axis}]
            if sample_axis is None and remaining:
                sample_axis = remaining[0]
            if sample_axis is not None:
                axes = [sample_axis, time_axis, node_axis]
                return np.transpose(arr, axes)
    # Fallback for documented pattern: raw .nc often gives (T,N,D), expected (N,T,D).
    if arr.shape[0] >= arr.shape[1]:
        return np.transpose(arr, (1, 0, 2))
    return arr


def _summary_from_adj(values: FloatArray) -> tuple[FloatArray, FloatArray | None]:
    arr = np.asarray(values, dtype=float)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        summary = (arr > 0).astype(int)
        np.fill_diagonal(summary, 0)
        return summary, None
    if arr.ndim == 3:
        # Accept either (lag,d,d) or (d,d,lag). Prefer dimensions where last two are square.
        if arr.shape[1] == arr.shape[2]:
            temporal = (arr > 0).astype(int)
        elif arr.shape[0] == arr.shape[1]:
            temporal = np.moveaxis(arr, -1, 0)
            temporal = (temporal > 0).astype(int)
        else:
            raise ValueError(f"Cannot interpret adjacency shape {arr.shape}.")
        summary = (np.max(temporal, axis=0) > 0).astype(int)
        np.fill_diagonal(summary, 0)
        return summary, temporal
    if arr.ndim > 3:
        # Collapse non-square leading dimensions conservatively.
        d = arr.shape[-1]
        if arr.shape[-2] != d:
            raise ValueError(f"Cannot interpret adjacency shape {arr.shape}.")
        summary = (np.any(arr > 0, axis=tuple(range(arr.ndim - 2)))).astype(int)
        np.fill_diagonal(summary, 0)
        return summary, None
    raise ValueError(f"Cannot interpret adjacency shape {arr.shape}.")


def load_causaldynamics_file(path: str | Path) -> DatasetBundle:
    """Load one CausalDynamics-style NetCDF file via xarray."""
    import xarray as xr

    p = Path(path)
    ds = xr.open_dataset(p)
    try:
        if "time_series" not in ds:
            raise ValueError(f"{p} has no 'time_series' variable.")
        ts = ds["time_series"]
        X = _reorder_time_series(ts.to_numpy(), tuple(ts.dims))
        adj_name = "adjacency_matrix_summary" if "adjacency_matrix_summary" in ds else "adjacency_matrix"
        true_summary = None
        true_lagged = None
        if adj_name in ds:
            true_summary, true_lagged = _summary_from_adj(ds[adj_name].to_numpy())
        n_vars = X.shape[-1]
        names = [f"X{i}" for i in range(n_vars)]
        metadata = {
            "path": str(p),
            "variables": list(ds.data_vars),
            "dims": {name: list(var.dims) for name, var in ds.data_vars.items()},
            "adjacency_variable": adj_name if adj_name in ds else None,
        }
        return DatasetBundle(
            name=_safe_case_name(p),
            X=X,
            true_summary_adj=true_summary,
            true_lagged_adj=true_lagged,
            variable_names=names,
            metadata=metadata,
        )
    finally:
        ds.close()


def iter_causaldynamics(
    data_dir: str | Path,
    max_files: int | None = None,
    pattern: str = "*.nc",
) -> list[DatasetBundle]:
    root = Path(data_dir)
    files = sorted(root.rglob(pattern))
    if max_files is not None:
        files = files[: int(max_files)]
    return [load_causaldynamics_file(path) for path in files]
