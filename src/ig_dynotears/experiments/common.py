from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ig_dynotears.metrics import evaluate_summary_graph
from ig_dynotears.model import IGDynoTears
from ig_dynotears.preprocessing import fill_missing_causal


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    text = value.strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value}")


def save_json(path: str | Path, obj: Any) -> None:
    def safe(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, dict):
            return {str(k): safe(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [safe(x) for x in v]
        return v

    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(safe(obj), f, indent=2)


def save_yaml(path: str | Path, obj: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def run_one_model(
    X: np.ndarray,
    true_adj: np.ndarray | None,
    variable_names: list[str] | None,
    out_dir: Path,
    max_lag: int,
    lambda_l1: float,
    threshold_grid: list[float],
    include_contemporaneous: bool,
    use_fisher_score: bool,
    missing_policy: str = "ffill",
    max_iter: int = 100,
    max_outer_iter: int = 10,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    X_clean = fill_missing_causal(np.asarray(X, dtype=float), policy=missing_policy)
    model = IGDynoTears(
        max_lag=max_lag,
        include_contemporaneous=include_contemporaneous,
        lambda_l1=lambda_l1,
        fisher_weighted=True,
        two_stage_fisher=False,
        standardize=True,
        max_iter=max_iter,
        max_outer_iter=max_outer_iter,
        threshold=float(threshold_grid[0]) if threshold_grid else 0.05,
    ).fit(X_clean, variable_names=variable_names)
    result = model.to_result()
    scores = result.summary_fisher_score if use_fisher_score else result.summary_score
    metrics: dict[str, Any]
    if true_adj is not None and true_adj.shape == scores.shape:
        metrics = evaluate_summary_graph(scores, true_adj, thresholds=threshold_grid)
    else:
        metrics = {"metrics_available": False}
    metrics.update(
        {
            "lambda_l1": float(lambda_l1),
            "max_lag": int(max_lag),
            "include_contemporaneous": bool(include_contemporaneous),
            "use_fisher_score": bool(use_fisher_score),
        }
    )
    model.save_results(out_dir, threshold=metrics.get("best_threshold", threshold_grid[0]), metrics=metrics)
    return metrics


def write_leaderboard(rows: list[dict[str, Any]], out_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        leaderboard = df
    else:
        sort_cols = [c for c in ["auprc", "auroc", "best_f1"] if c in df.columns]
        leaderboard = df.sort_values(sort_cols, ascending=False, na_position="last") if sort_cols else df
    df.to_csv(out_dir / "aggregate_metrics.csv", index=False)
    leaderboard.to_csv(out_dir / "leaderboard.csv", index=False)
    return leaderboard
