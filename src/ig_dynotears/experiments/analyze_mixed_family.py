from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


REQUIRED_FILES = {
    "metrics": "aggregate_metrics.csv",
    "edges": "edge_scores.csv",
    "oracle": "oracle_edge_effects.csv",
    "score_oracle": "score_vs_oracle_kl.csv",
}

FOCAL_METHODS = [
    "ig_dynotears_fisher_score",
    "dynotears_vanilla",
    "dynotears_raw_score",
    "kl_gain_post_selection",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze mixed-family Fisher/KL novelty benchmark outputs."
    )
    parser.add_argument("--results-dir", default="results/mixed_family_novelty_full")
    parser.add_argument("--out", default="results/mixed_family_diagnostics")
    parser.add_argument("--top-n", type=int, default=50)
    return parser.parse_args()


def _spearman(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(mask.sum()) < 2:
        return float("nan")
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    if np.unique(x_arr).size < 2 or np.unique(y_arr).size < 2:
        return float("nan")
    return float(pd.Series(x_arr).corr(pd.Series(y_arr), method="spearman"))


def _kendall(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(mask.sum()) < 2:
        return float("nan")
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    if np.unique(x_arr).size < 2 or np.unique(y_arr).size < 2:
        return float("nan")
    return float(pd.Series(x_arr).corr(pd.Series(y_arr), method="kendall"))


def _rank_inversion_rate(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    if x_arr.size < 2:
        return float("nan")
    inversions = 0
    compared = 0
    for a in range(x_arr.size):
        for b in range(a + 1, x_arr.size):
            dx = x_arr[a] - x_arr[b]
            dy = y_arr[a] - y_arr[b]
            if abs(dx) <= 1e-12 or abs(dy) <= 1e-12:
                continue
            compared += 1
            if dx * dy < 0:
                inversions += 1
    if compared == 0:
        return float("nan")
    return float(inversions / compared)


def _auprc(y_true: pd.Series | np.ndarray, score: pd.Series | np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    mask = np.isfinite(s)
    y = y[mask]
    s = s[mask]
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def _auroc(y_true: pd.Series | np.ndarray, score: pd.Series | np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    mask = np.isfinite(s)
    y = y[mask]
    s = s[mask]
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _dcg(gains: np.ndarray) -> float:
    gains = np.asarray(gains, dtype=float)
    if gains.size == 0:
        return float("nan")
    discounts = 1.0 / np.log2(np.arange(gains.size, dtype=float) + 2.0)
    return float(np.sum(gains * discounts))


def _top_k_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    if k <= 0:
        return float("nan")
    k = min(k, a.size, b.size)
    a_top = set(np.argsort(a)[::-1][:k].tolist())
    b_top = set(np.argsort(b)[::-1][:k].tolist())
    return float(len(a_top & b_top) / k)


def load_mixed_family_results(results_dir: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(results_dir)
    missing = [name for name in REQUIRED_FILES.values() if not (root / name).exists()]
    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing required mixed-family result files in {root}: {joined}"
        )
    return {key: pd.read_csv(root / name) for key, name in REQUIRED_FILES.items()}


def method_delta_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    required = {"case", "regime", "method", "auprc", "oracle_spearman"}
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"aggregate_metrics.csv is missing columns: {sorted(missing)}")

    pivot = metrics.pivot_table(
        index=["case", "regime"],
        columns="method",
        values=[
            col
            for col in [
                "auprc",
                "oracle_spearman",
                "oracle_spearman_true_edges",
                "strong_effect_auprc",
            ]
            if col in metrics.columns
        ],
        aggfunc="first",
    )
    rows: list[dict[str, Any]] = []
    for (case, regime), row in pivot.iterrows():
        out: dict[str, Any] = {"case": case, "regime": regime}
        if ("auprc", "ig_dynotears_fisher_score") in pivot.columns:
            out["auprc_fisher"] = row[("auprc", "ig_dynotears_fisher_score")]
        if ("auprc", "dynotears_raw_score") in pivot.columns:
            out["auprc_raw"] = row[("auprc", "dynotears_raw_score")]
        if {"auprc_fisher", "auprc_raw"} <= set(out):
            out["fisher_minus_raw_auprc"] = out["auprc_fisher"] - out["auprc_raw"]
        if ("oracle_spearman", "ig_dynotears_fisher_score") in pivot.columns:
            out["oracle_spearman_fisher"] = row[
                ("oracle_spearman", "ig_dynotears_fisher_score")
            ]
        if ("oracle_spearman", "dynotears_raw_score") in pivot.columns:
            out["oracle_spearman_raw"] = row[("oracle_spearman", "dynotears_raw_score")]
        if {"oracle_spearman_fisher", "oracle_spearman_raw"} <= set(out):
            out["fisher_minus_raw_oracle_spearman"] = (
                out["oracle_spearman_fisher"] - out["oracle_spearman_raw"]
            )
        if ("oracle_spearman_true_edges", "ig_dynotears_fisher_score") in pivot.columns:
            out["oracle_spearman_true_edges_fisher"] = row[
                ("oracle_spearman_true_edges", "ig_dynotears_fisher_score")
            ]
        if ("oracle_spearman_true_edges", "dynotears_raw_score") in pivot.columns:
            out["oracle_spearman_true_edges_raw"] = row[
                ("oracle_spearman_true_edges", "dynotears_raw_score")
            ]
        if {"oracle_spearman_true_edges_fisher", "oracle_spearman_true_edges_raw"} <= set(
            out
        ):
            out["fisher_minus_raw_oracle_spearman_true_edges"] = (
                out["oracle_spearman_true_edges_fisher"]
                - out["oracle_spearman_true_edges_raw"]
            )
        if ("strong_effect_auprc", "ig_dynotears_fisher_score") in pivot.columns:
            out["strong_effect_auprc_fisher"] = row[
                ("strong_effect_auprc", "ig_dynotears_fisher_score")
            ]
        if ("strong_effect_auprc", "dynotears_raw_score") in pivot.columns:
            out["strong_effect_auprc_raw"] = row[
                ("strong_effect_auprc", "dynotears_raw_score")
            ]
        if {"strong_effect_auprc_fisher", "strong_effect_auprc_raw"} <= set(out):
            out["fisher_minus_raw_strong_effect_auprc"] = (
                out["strong_effect_auprc_fisher"] - out["strong_effect_auprc_raw"]
            )
        rows.append(out)
    return pd.DataFrame(rows)


def regime_method_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    aggregations: dict[str, tuple[str, str]] = {
        "cases": ("case", "nunique"),
        "auprc_mean": ("auprc", "mean"),
        "auroc_mean": ("auroc", "mean"),
        "best_f1_mean": ("best_f1", "mean"),
        "precision_at_true_edges_mean": ("precision_at_true_edges", "mean"),
        "shd_mean": ("shd", "mean"),
        "oracle_spearman_mean": ("oracle_spearman", "mean"),
        "runtime_sec_mean": ("runtime_sec", "mean"),
    }
    for col in [
        "oracle_spearman_true_edges",
        "oracle_kendall_true_edges",
        "ndcg_effect_at_true_edges",
        "effect_mass_at_true_edges",
        "effect_regret_at_true_edges",
        "strong_effect_auprc",
        "strong_effect_auroc",
        "strong_effect_best_f1",
    ]:
        if col in metrics.columns:
            aggregations[f"{col}_mean"] = (col, "mean")
    return (
        metrics.groupby(["regime", "method"], dropna=False)
        .agg(**aggregations)
        .reset_index()
        .sort_values(["regime", "auprc_mean", "oracle_spearman_mean"], ascending=[True, False, False])
    )


def effect_recovery_from_edges(edges: pd.DataFrame, strong_quantile: float = 0.75) -> pd.DataFrame:
    required = {"case", "regime", "method", "source", "target", "score", "oracle_kl_effect", "is_edge"}
    missing = required - set(edges.columns)
    if missing:
        raise ValueError(f"edge_scores.csv is missing columns: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    work = edges[edges["source"] != edges["target"]].copy()
    for keys, group in work.groupby(["case", "regime", "method"], dropna=False):
        case, regime, method = keys
        true_group = group[group["is_edge"] > 0].copy()
        n_true = int(len(true_group))
        if n_true:
            k = max(1, int(np.ceil(0.25 * n_true)))
            score_order = np.argsort(np.asarray(true_group["score"], dtype=float))[::-1][:k]
            effect_values = np.asarray(true_group["oracle_kl_effect"], dtype=float)
            selected_effect = effect_values[score_order]
            ideal_effect = np.sort(effect_values)[::-1][:k]
            total_effect = float(np.sum(effect_values))
            ideal_mass = float(np.sum(ideal_effect))
            ideal_dcg = _dcg(ideal_effect)
            ndcg = _dcg(selected_effect) / ideal_dcg if ideal_dcg > 0 else float("nan")
            effect_mass = (
                float(np.sum(selected_effect)) / total_effect if total_effect > 0 else float("nan")
            )
            effect_regret = ideal_mass - float(np.sum(selected_effect))

            strong_k = max(1, int(np.ceil((1.0 - strong_quantile) * n_true)))
            strong_order = np.argsort(effect_values)[::-1][:strong_k]
            strong_index = set(true_group.iloc[strong_order].index.tolist())
        else:
            k = 0
            ndcg = effect_mass = effect_regret = float("nan")
            strong_index = set()

        strong_labels = group.index.to_series().isin(strong_index).astype(int)
        rows.append(
            {
                "case": case,
                "regime": regime,
                "method": method,
                "n_edges": int(len(group)),
                "n_true_edges": n_true,
                "effect_ranking_k": int(k),
                "oracle_spearman_true_edges": _spearman(
                    true_group["score"], true_group["oracle_kl_effect"]
                ),
                "oracle_kendall_true_edges": _kendall(
                    true_group["score"], true_group["oracle_kl_effect"]
                ),
                "ndcg_effect_at_true_edges": ndcg,
                "effect_mass_at_true_edges": effect_mass,
                "effect_regret_at_true_edges": effect_regret,
                "strong_effect_auprc": _auprc(strong_labels, group["score"]),
                "strong_effect_auroc": _auroc(strong_labels, group["score"]),
                "strong_effect_best_f1": float("nan"),
                "n_strong_effect_edges": int(strong_labels.sum()),
            }
        )
    return pd.DataFrame(rows)


def effect_recovery_summary(effect_rows: pd.DataFrame) -> pd.DataFrame:
    if effect_rows.empty:
        return effect_rows
    return (
        effect_rows.groupby(["regime", "method"], dropna=False)
        .agg(
            cases=("case", "nunique"),
            oracle_spearman_true_edges_mean=("oracle_spearman_true_edges", "mean"),
            oracle_kendall_true_edges_mean=("oracle_kendall_true_edges", "mean"),
            ndcg_effect_at_true_edges_mean=("ndcg_effect_at_true_edges", "mean"),
            effect_mass_at_true_edges_mean=("effect_mass_at_true_edges", "mean"),
            effect_regret_at_true_edges_mean=("effect_regret_at_true_edges", "mean"),
            strong_effect_auprc_mean=("strong_effect_auprc", "mean"),
            strong_effect_auroc_mean=("strong_effect_auroc", "mean"),
            n_strong_effect_edges_mean=("n_strong_effect_edges", "mean"),
        )
        .reset_index()
        .sort_values(
            ["regime", "oracle_spearman_true_edges_mean", "strong_effect_auprc_mean"],
            ascending=[True, False, False],
        )
    )


def family_method_summary(edges: pd.DataFrame) -> pd.DataFrame:
    required = {"regime", "method", "target_family", "score", "oracle_kl_effect", "is_edge"}
    missing = required - set(edges.columns)
    if missing:
        raise ValueError(f"edge_scores.csv is missing columns: {sorted(missing)}")

    rows = []
    for keys, group in edges.groupby(["regime", "method", "target_family"], dropna=False):
        regime, method, target_family = keys
        true_scores = group.loc[group["is_edge"] > 0, "score"]
        false_scores = group.loc[group["is_edge"] <= 0, "score"]
        rows.append(
            {
                "regime": regime,
                "method": method,
                "target_family": target_family,
                "n_edges": int(len(group)),
                "n_true_edges": int(group["is_edge"].sum()),
                "auprc": _auprc(group["is_edge"], group["score"]),
                "auroc": _auroc(group["is_edge"], group["score"]),
                "score_oracle_spearman": _spearman(group["score"], group["oracle_kl_effect"]),
                "mean_score_true_edges": float(true_scores.mean()) if len(true_scores) else float("nan"),
                "mean_score_false_edges": float(false_scores.mean()) if len(false_scores) else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values(["regime", "method", "target_family"])


def _oracle_summary_edges(oracle: pd.DataFrame) -> pd.DataFrame:
    required = {"case", "regime", "source", "target", "coefficient", "oracle_kl_effect", "is_edge"}
    missing = required - set(oracle.columns)
    if missing:
        raise ValueError(f"oracle_edge_effects.csv is missing columns: {sorted(missing)}")
    work = oracle.copy()
    work["abs_coefficient"] = work["coefficient"].abs()
    return (
        work.groupby(["case", "regime", "source", "target"], dropna=False)
        .agg(
            abs_coefficient=("abs_coefficient", "max"),
            oracle_kl_effect=("oracle_kl_effect", "max"),
            is_edge=("is_edge", "max"),
            target_family=("target_family", "first"),
        )
        .reset_index()
    )


def _lagged_abscoef_oracle_by_regime(oracle: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    work = oracle.copy()
    work["abs_coefficient"] = work["coefficient"].abs()
    for regime, group in work[work["is_edge"] > 0].groupby("regime", dropna=False):
        out[str(regime)] = _spearman(group["abs_coefficient"], group["oracle_kl_effect"])
    return out


def oracle_vs_score_summary(edges: pd.DataFrame, oracle: pd.DataFrame) -> pd.DataFrame:
    rows = []
    lagged_abscoef_spearman = _lagged_abscoef_oracle_by_regime(oracle)
    for (regime, method), group in edges.groupby(["regime", "method"], dropna=False):
        true_group = group[group["is_edge"] > 0]
        rows.append(
            {
                "regime": regime,
                "method": method,
                "n_edges": int(len(group)),
                "score_oracle_spearman": _spearman(
                    true_group["score"], true_group["oracle_kl_effect"]
                ),
                "score_oracle_auprc": _auprc(group["is_edge"], group["score"]),
                "score_oracle_auroc": _auroc(group["is_edge"], group["score"]),
                "rank_inversion_rate": _rank_inversion_rate(
                    true_group["score"], true_group["oracle_kl_effect"]
                ),
                "abscoef_oracle_spearman_lagged": lagged_abscoef_spearman.get(
                    str(regime), float("nan")
                ),
            }
        )

    oracle_summary = _oracle_summary_edges(oracle)
    for regime, group in oracle_summary.groupby("regime", dropna=False):
        true_group = group[group["is_edge"] > 0]
        rows.append(
            {
                "regime": regime,
                "method": "abs_coefficient_oracle",
                "n_edges": int(len(group)),
                "score_oracle_spearman": _spearman(
                    true_group["abs_coefficient"], true_group["oracle_kl_effect"]
                ),
                "score_oracle_auprc": _auprc(group["is_edge"], group["abs_coefficient"]),
                "score_oracle_auroc": _auroc(group["is_edge"], group["abs_coefficient"]),
                "rank_inversion_rate": _rank_inversion_rate(
                    true_group["abs_coefficient"], true_group["oracle_kl_effect"]
                ),
                "abscoef_oracle_spearman_lagged": lagged_abscoef_spearman.get(
                    str(regime), float("nan")
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["regime", "score_oracle_spearman"], ascending=[True, False])


def top_false_tables(edges: pd.DataFrame, top_n: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
    focal = edges[edges["method"].isin(FOCAL_METHODS)].copy()
    fps = (
        focal[focal["is_edge"] <= 0]
        .sort_values(["method", "score"], ascending=[True, False])
        .groupby("method", group_keys=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    fns = (
        focal[focal["is_edge"] > 0]
        .sort_values(["method", "score"], ascending=[True, True])
        .groupby("method", group_keys=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return fps, fns


def score_identity_summary(edges: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("ig_dynotears", "ig_dynotears_fisher_score"),
        ("dynotears_vanilla", "dynotears_raw_score"),
        ("conditional_var_granger", "kl_gain_post_selection"),
    ]
    required = {"case", "regime", "method", "source", "target", "score", "is_edge"}
    missing = required - set(edges.columns)
    if missing:
        raise ValueError(f"edge_scores.csv is missing columns: {sorted(missing)}")

    columns = [
        "regime",
        "method_left",
        "method_right",
        "n_edges",
        "top_k",
        "pearson",
        "spearman",
        "top_k_overlap",
        "effectively_identical",
    ]
    rows: list[dict[str, Any]] = []
    key_cols = ["case", "regime", "source", "target"]
    pivot = edges[edges["source"] != edges["target"]].pivot_table(
        index=key_cols,
        columns="method",
        values="score",
        aggfunc="first",
    )
    truth = (
        edges[edges["source"] != edges["target"]]
        .groupby(key_cols, dropna=False)["is_edge"]
        .max()
        .reset_index()
        .set_index(key_cols)
    )
    for regime in edges["regime"].dropna().unique():
        regime_keys = [idx for idx in pivot.index if idx[1] == regime]
        if not regime_keys:
            continue
        regime_pivot = pivot.loc[regime_keys]
        regime_truth = truth.loc[regime_keys]
        n_true = int(regime_truth["is_edge"].sum())
        for left, right in pairs:
            if left not in regime_pivot.columns or right not in regime_pivot.columns:
                continue
            left_scores = np.asarray(regime_pivot[left], dtype=float)
            right_scores = np.asarray(regime_pivot[right], dtype=float)
            mask = np.isfinite(left_scores) & np.isfinite(right_scores)
            left_scores = left_scores[mask]
            right_scores = right_scores[mask]
            k = n_true if n_true > 0 else max(1, int(np.ceil(0.1 * left_scores.size)))
            pearson = (
                float(np.corrcoef(left_scores, right_scores)[0, 1])
                if left_scores.size >= 2
                and np.unique(left_scores).size >= 2
                and np.unique(right_scores).size >= 2
                else float("nan")
            )
            spearman = _spearman(left_scores, right_scores)
            top_overlap = _top_k_overlap(left_scores, right_scores, k)
            rows.append(
                {
                    "regime": regime,
                    "method_left": left,
                    "method_right": right,
                    "n_edges": int(left_scores.size),
                    "top_k": int(min(k, left_scores.size)),
                    "pearson": pearson,
                    "spearman": spearman,
                    "top_k_overlap": top_overlap,
                    "effectively_identical": bool(
                        np.isfinite(spearman)
                        and spearman >= 0.999999
                        and np.isfinite(top_overlap)
                        and top_overlap >= 0.999999
                    ),
                }
            )
    return pd.DataFrame(rows, columns=columns).sort_values(["regime", "method_left", "method_right"])


def _mean_delta_by_regime(delta: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "fisher_minus_raw_auprc",
        "fisher_minus_raw_oracle_spearman",
        "fisher_minus_raw_oracle_spearman_true_edges",
        "fisher_minus_raw_strong_effect_auprc",
    ]
    existing = [col for col in cols if col in delta.columns]
    if not existing:
        return pd.DataFrame()
    return delta.groupby("regime", dropna=False)[existing].mean().reset_index()


def write_report(
    out: Path,
    metrics: pd.DataFrame,
    delta: pd.DataFrame,
    regime_summary: pd.DataFrame,
    family_summary: pd.DataFrame,
    oracle_summary: pd.DataFrame,
    effect_summary: pd.DataFrame,
    identity_summary: pd.DataFrame,
) -> None:
    def table(df: pd.DataFrame) -> str:
        return "```text\n" + df.to_string(index=False) + "\n```"

    overall = (
        metrics.groupby("method", dropna=False)
        .agg(
            cases=("case", "nunique"),
            auprc_mean=("auprc", "mean"),
            auroc_mean=("auroc", "mean"),
            oracle_spearman_mean=("oracle_spearman", "mean"),
            oracle_spearman_true_edges_mean=(
                "oracle_spearman_true_edges",
                "mean",
            )
            if "oracle_spearman_true_edges" in metrics.columns
            else ("oracle_spearman", "mean"),
            strong_effect_auprc_mean=("strong_effect_auprc", "mean")
            if "strong_effect_auprc" in metrics.columns
            else ("auprc", "mean"),
        )
        .reset_index()
        .sort_values(["auprc_mean", "auroc_mean"], ascending=False)
    )
    delta_by_regime = _mean_delta_by_regime(delta)
    no_standardize_methods = sorted(
        [m for m in metrics["method"].dropna().unique() if str(m).endswith("_no_standardize")]
    )

    selected = overall[
        overall["method"].isin(
            [
                "ig_dynotears_fisher_score",
                "ig_dynotears_fisher_score_no_standardize",
                "dynotears_raw_score",
                "dynotears_raw_score_no_standardize",
                "dynotears_vanilla",
                "dynotears_vanilla_no_standardize",
                "kl_gain_post_selection",
                "ig_dynotears_two_stage_fisher",
            ]
        )
    ]
    std_compare_rows = []
    for regime, group in regime_summary.groupby("regime", dropna=False):
        by_method = group.set_index("method")
        needed = [
            "ig_dynotears_fisher_score_no_standardize",
            "dynotears_raw_score_no_standardize",
            "dynotears_raw_score",
        ]
        if all(method in by_method.index for method in needed):
            fisher_no_std = float(
                by_method.loc["ig_dynotears_fisher_score_no_standardize", "auprc_mean"]
            )
            raw_no_std = float(by_method.loc["dynotears_raw_score_no_standardize", "auprc_mean"])
            raw_std = float(by_method.loc["dynotears_raw_score", "auprc_mean"])
            std_compare_rows.append(
                {
                    "regime": regime,
                    "fisher_no_standardize_auprc": fisher_no_std,
                    "raw_no_standardize_auprc": raw_no_std,
                    "raw_standardized_auprc": raw_std,
                    "fisher_no_std_minus_raw_no_std": fisher_no_std - raw_no_std,
                    "fisher_no_std_minus_raw_std": fisher_no_std - raw_std,
                }
            )
    std_compare = pd.DataFrame(std_compare_rows)
    best_family = family_summary.sort_values("auprc", ascending=False).head(10)
    best_effect = (
        effect_summary.sort_values(
            ["oracle_spearman_true_edges_mean", "strong_effect_auprc_mean"],
            ascending=False,
        ).head(12)
        if not effect_summary.empty
        else pd.DataFrame()
    )
    duplicate_rows = (
        identity_summary[identity_summary["effectively_identical"] == True]  # noqa: E712
        if not identity_summary.empty
        else pd.DataFrame()
    )
    coeff_rows = oracle_summary[oracle_summary["method"] == "abs_coefficient_oracle"]
    readiness_rows = []
    for _, row in coeff_rows.iterrows():
        spearman = float(row["score_oracle_spearman"])
        inversion = float(row["rank_inversion_rate"])
        ready = (np.isfinite(spearman) and spearman <= 0.35) or (
            np.isfinite(inversion) and inversion >= 0.45
        )
        readiness_rows.append(
            {
                "regime": row["regime"],
                "abscoef_oracle_spearman_summary": spearman,
                "abscoef_oracle_spearman_lagged": row["abscoef_oracle_spearman_lagged"],
                "rank_inversion_rate": inversion,
                "novelty_readiness": "good" if ready else "weak",
            }
        )
    readiness = pd.DataFrame(readiness_rows)

    lines = [
        "# Mixed-family Fisher/KL diagnostics",
        "",
        "## Inputs",
        "",
        f"- Metric rows: {len(metrics)}",
        f"- Methods: {', '.join(sorted(metrics['method'].dropna().unique()))}",
        f"- No-standardize methods present: {', '.join(no_standardize_methods) if no_standardize_methods else 'none'}",
        "",
        "## Selected method summary",
        "",
        table(selected.round(6)) if not selected.empty else "No selected methods found.",
        "",
        "## Causal effect ranking",
        "",
        table(best_effect.round(6))
        if not best_effect.empty
        else "Effect-recovery summary could not be computed.",
        "",
        "## Fisher minus raw by regime",
        "",
        table(delta_by_regime.round(6))
        if not delta_by_regime.empty
        else "Fisher/raw deltas could not be computed.",
        "",
        "## Standardization ablation",
        "",
        table(std_compare.round(6))
        if not std_compare.empty
        else "No no-standardize variants found in these inputs.",
        "",
        "## Raw coefficient vs oracle KL",
        "",
        table(coeff_rows.round(6))
        if not coeff_rows.empty
        else "Raw coefficient/oracle summary could not be computed.",
        "",
        "## Novelty readiness by regime",
        "",
        table(readiness.round(6))
        if not readiness.empty
        else "Novelty readiness could not be computed.",
        "",
        "## Best family-level rows by AUPRC",
        "",
        table(best_family.round(6))
        if not best_family.empty
        else "Family summary is empty.",
        "",
        "## Score identity checks",
        "",
        table(identity_summary.round(6))
        if not identity_summary.empty
        else "Score identity summary could not be computed.",
        "",
        "## Interpretation",
        "",
    ]
    if no_standardize_methods:
        lines.append(
            "- No-standardize rows are present, so compare them against standardized rows in "
            "`regime_method_summary.csv` before blaming Fisher/KL scoring itself."
        )
        if not std_compare.empty:
            if (std_compare["fisher_no_std_minus_raw_no_std"] > 0).all():
                lines.append(
                    "- Fisher without standardization beats raw without standardization in every reported regime."
                )
            if (std_compare["fisher_no_std_minus_raw_std"] > 0).any():
                lines.append(
                    "- Fisher without standardization also beats standardized raw in at least one reported regime."
                )
    else:
        lines.append(
            "- The current full-run inputs contain no no-standardize variants; the standardization "
            "hypothesis needs the targeted rerun."
        )
    if not delta_by_regime.empty:
        mean_delta = float(delta_by_regime["fisher_minus_raw_auprc"].mean())
        if mean_delta > 0:
            lines.append("- Fisher score has a positive mean AUPRC delta over raw score in these inputs.")
        else:
            lines.append(
                "- Fisher score has a non-positive mean AUPRC delta over raw score in these inputs."
            )
        if "fisher_minus_raw_oracle_spearman_true_edges" in delta_by_regime.columns:
            true_edge_delta = float(
                delta_by_regime["fisher_minus_raw_oracle_spearman_true_edges"].mean()
            )
            if true_edge_delta > 0:
                lines.append(
                    "- Fisher score has a positive true-edge oracle ranking delta over raw score."
                )
            else:
                lines.append(
                    "- Fisher score does not improve true-edge oracle ranking over raw score on average."
                )
    if not duplicate_rows.empty:
        lines.append(
            "- Some method pairs are effectively identical in score ranking; treat those rows as aliases or monotone transforms in the main comparison."
        )
    if not readiness.empty:
        good = readiness[readiness["novelty_readiness"] == "good"]
        if not good.empty:
            lines.append(
                "- Regimes marked `good` have weak raw coefficient/oracle alignment and are the strongest novelty stress tests."
            )
        weak = readiness[readiness["novelty_readiness"] == "weak"]
        if not weak.empty:
            lines.append(
                "- Regimes marked `weak` still let raw coefficients act as strong oracle-effect proxies."
            )
    lines.extend(
        [
            "- If no-standardize Fisher improves on `S1`/`S4`, standardization was likely neutralizing the scale-effect regimes.",
            "- If Fisher still loses on mixed Bernoulli/Poisson targets, the current Gaussian v0 is probably insufficient for the stronger mixed-family claim.",
            "",
            "## Output tables",
            "",
            "- `method_delta_summary.csv`",
            "- `regime_method_summary.csv`",
            "- `family_method_summary.csv`",
            "- `oracle_vs_score_summary.csv`",
            "- `effect_recovery_summary.csv`",
            "- `score_identity_summary.csv`",
            "- `top_false_positives.csv`",
            "- `top_false_negatives.csv`",
        ]
    )
    (out / "diagnostics_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(results_dir: str | Path, out_dir: str | Path, top_n: int = 50) -> None:
    data = load_mixed_family_results(results_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    delta = method_delta_summary(data["metrics"])
    regime_summary = regime_method_summary(data["metrics"])
    family_summary = family_method_summary(data["edges"])
    oracle_summary = oracle_vs_score_summary(data["edges"], data["oracle"])
    effect_rows = effect_recovery_from_edges(data["edges"])
    effect_summary = effect_recovery_summary(effect_rows)
    identity_summary = score_identity_summary(data["edges"])
    fps, fns = top_false_tables(data["edges"], top_n=top_n)

    delta.to_csv(out / "method_delta_summary.csv", index=False)
    regime_summary.to_csv(out / "regime_method_summary.csv", index=False)
    family_summary.to_csv(out / "family_method_summary.csv", index=False)
    oracle_summary.to_csv(out / "oracle_vs_score_summary.csv", index=False)
    effect_rows.to_csv(out / "effect_recovery_cases.csv", index=False)
    effect_summary.to_csv(out / "effect_recovery_summary.csv", index=False)
    identity_summary.to_csv(out / "score_identity_summary.csv", index=False)
    fps.to_csv(out / "top_false_positives.csv", index=False)
    fns.to_csv(out / "top_false_negatives.csv", index=False)
    write_report(
        out,
        data["metrics"],
        delta,
        regime_summary,
        family_summary,
        oracle_summary,
        effect_summary,
        identity_summary,
    )

    print(f"Saved mixed-family diagnostics to: {out}")


def main() -> None:
    args = parse_args()
    analyze(args.results_dir, args.out, top_n=args.top_n)


if __name__ == "__main__":
    main()
