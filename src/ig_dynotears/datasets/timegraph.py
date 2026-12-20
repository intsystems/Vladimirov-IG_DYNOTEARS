from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    X: FloatArray
    true_summary_adj: FloatArray | None = None
    true_lagged_adj: FloatArray | None = None
    variable_names: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


_TIME_COLUMNS = {"time", "t", "timestamp", "index", "unnamed: 0", "step"}
_HIDDEN_PATTERNS = re.compile(r"^(u|U|confounder|hidden|latent)(\d+)?$", re.IGNORECASE)
_VAR_PATTERN = re.compile(r"^(X_?\d+|x_?\d+|V\d+|v\d+|var_?\d+)$")


def _drop_non_observed_columns(df: pd.DataFrame, include_hidden: bool = False) -> pd.DataFrame:
    cols: list[str] = []
    for col in df.columns:
        text = str(col).strip()
        low = text.lower()
        if low in _TIME_COLUMNS:
            continue
        if low.startswith("unnamed"):
            continue
        if not include_hidden and _HIDDEN_PATTERNS.match(text):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return df.loc[:, cols]


def _load_adjacency(path: Path, n_vars: int) -> tuple[FloatArray | None, FloatArray | None, str | None]:
    candidates = []
    for pattern in ["*adj*.npy", "*true*.npy", "*graph*.npy", "*adj*.csv", "*true*.csv", "*graph*.csv"]:
        candidates.extend(path.glob(pattern))
    for cand in sorted(set(candidates)):
        if cand.suffix.lower() == ".npy":
            arr = np.load(cand)
        else:
            try:
                arr = pd.read_csv(cand, header=None).to_numpy(dtype=float)
            except Exception:
                arr = pd.read_csv(cand, index_col=0).to_numpy(dtype=float)
        arr = np.squeeze(arr)
        if arr.shape == (n_vars, n_vars):
            summary = (arr > 0).astype(int)
            np.fill_diagonal(summary, 0)
            return summary, None, str(cand)
        if arr.ndim == 3 and arr.shape[1:] == (n_vars, n_vars):
            temporal = (arr > 0).astype(int)
            summary = (np.max(temporal, axis=0) > 0).astype(int)
            np.fill_diagonal(summary, 0)
            return summary, temporal, str(cand)
    return None, None, None


def _parse_structural_equations(path: Path, variable_names: list[str]) -> tuple[FloatArray, FloatArray, list[str]]:
    """Conservative parser for common TimeGraph structural-equation text formats."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    n = len(variable_names)
    name_to_idx = {name: i for i, name in enumerate(variable_names)}
    temporal_edges: dict[tuple[int, int, int], bool] = {}
    warnings: list[str] = []

    # Direct arrow notation: X2[t-1] -> X1[t]
    arrow = re.compile(
        r"(?P<src>[A-Za-z]+_?\d+)\s*(?:\[\s*t\s*-\s*(?P<lag>\d+)\s*\]|_t-(?P<lag2>\d+))\s*->\s*"
        r"(?P<dst>[A-Za-z]+_?\d+)\s*(?:\[\s*t\s*\]|_t)?"
    )
    for match in arrow.finditer(text):
        src = match.group("src")
        dst = match.group("dst")
        lag = int(match.group("lag") or match.group("lag2") or 1)
        if src in name_to_idx and dst in name_to_idx and lag >= 1:
            temporal_edges[(lag, name_to_idx[src], name_to_idx[dst])] = True

    # Equation notation: X1[t] = ... X2[t-2] ...
    eq = re.compile(r"(?P<dst>[A-Za-z]+_?\d+)\s*(?:\[\s*t\s*\]|_t)?\s*=")
    dep = re.compile(
        r"(?P<src>[A-Za-z]+_?\d+)\s*(?:\[\s*t\s*-\s*(?P<lag>\d+)\s*\]|_t-(?P<lag2>\d+)|_\{t-(?P<lag3>\d+)\})"
    )
    for line in text.splitlines():
        m = eq.search(line)
        if not m:
            continue
        dst = m.group("dst")
        if dst not in name_to_idx:
            continue
        rhs = line[m.end() :]
        for dm in dep.finditer(rhs):
            src = dm.group("src")
            lag = int(dm.group("lag") or dm.group("lag2") or dm.group("lag3") or 1)
            if src in name_to_idx and lag >= 1:
                temporal_edges[(lag, name_to_idx[src], name_to_idx[dst])] = True

    max_lag = max([lag for lag, _, _ in temporal_edges], default=1)
    temporal = np.zeros((max_lag, n, n), dtype=int)
    for lag, src, dst in temporal_edges:
        temporal[lag - 1, src, dst] = 1
    summary = (np.max(temporal, axis=0) > 0).astype(int)
    np.fill_diagonal(summary, 0)
    if not temporal_edges:
        warnings.append(f"No structural edges parsed from {path.name}.")
    return summary, temporal, warnings


def load_timegraph_case(case_dir_or_csv: str | Path, include_hidden: bool = False) -> DatasetBundle:
    p = Path(case_dir_or_csv)
    if p.is_dir():
        csvs = sorted([x for x in p.glob("*.csv") if not re.search(r"adj|true|graph", x.name, re.I)])
        if not csvs:
            raise ValueError(f"No time-series CSV found in {p}.")
        csv_path = csvs[0]
        case_dir = p
    else:
        csv_path = p
        case_dir = p.parent
    df_raw = pd.read_csv(csv_path)
    df = _drop_non_observed_columns(df_raw, include_hidden=include_hidden)
    if df.empty:
        raise ValueError(f"No numeric observed columns found in {csv_path}.")
    variable_names = [str(c) for c in df.columns]
    X = df.to_numpy(dtype=float)
    summary, temporal, gt_source = _load_adjacency(case_dir, len(variable_names))
    parse_warnings: list[str] = []
    if summary is None:
        txts = sorted(case_dir.glob("*.txt"))
        for txt in txts:
            summary_tmp, temporal_tmp, warnings_tmp = _parse_structural_equations(txt, variable_names)
            parse_warnings.extend(warnings_tmp)
            if np.any(summary_tmp):
                summary, temporal, gt_source = summary_tmp, temporal_tmp, str(txt)
                break
    metadata = {
        "csv_path": str(csv_path),
        "ground_truth_source": gt_source,
        "parse_warnings": parse_warnings,
        "include_hidden": bool(include_hidden),
    }
    return DatasetBundle(
        name=case_dir.name,
        X=X,
        true_summary_adj=summary,
        true_lagged_adj=temporal,
        variable_names=variable_names,
        metadata=metadata,
    )


def iter_timegraph(
    data_dir: str | Path,
    dataset_ids: list[str] | None = None,
    max_files_per_id: int | None = None,
    include_hidden: bool = False,
) -> list[DatasetBundle]:
    root = Path(data_dir)
    bundles: list[DatasetBundle] = []
    if dataset_ids:
        for dataset_id in dataset_ids:
            matches = sorted([p for p in root.rglob("*") if p.is_dir() and p.name == dataset_id])
            if not matches and (root / dataset_id).exists():
                matches = [root / dataset_id]
            files: list[Path] = []
            for m in matches:
                files.extend([x for x in m.rglob("*.csv") if not re.search(r"adj|true|graph", x.name, re.I)])
            if max_files_per_id is not None:
                files = files[: int(max_files_per_id)]
            for f in files:
                try:
                    bundles.append(load_timegraph_case(f, include_hidden=include_hidden))
                except Exception as exc:  # pragma: no cover - reported by experiment script
                    bundles.append(
                        DatasetBundle(
                            name=f.stem,
                            X=np.empty((0, 0)),
                            metadata={"load_error": str(exc), "csv_path": str(f)},
                        )
                    )
    else:
        files = sorted([x for x in root.rglob("*.csv") if not re.search(r"adj|true|graph", x.name, re.I)])
        for f in files:
            bundles.append(load_timegraph_case(f, include_hidden=include_hidden))
    return bundles
