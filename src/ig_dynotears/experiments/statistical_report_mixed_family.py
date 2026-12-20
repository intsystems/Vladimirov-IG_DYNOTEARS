from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest


DEFAULT_METRICS = [
    "auprc",
    "auroc",
    "oracle_spearman_true_edges",
    "strong_effect_auprc",
    "ndcg_effect_at_true_edges",
    "effect_mass_at_true_edges",
]

DEFAULT_COMPARISONS = [
    ("ig_dynotears_fisher_score_original_scale", "dynotears_raw_score"),
    ("ig_dynotears_fisher_score", "dynotears_raw_score"),
    ("ig_dynotears_fisher_score_no_standardize", "dynotears_raw_score_no_standardize"),
    ("ig_dynotears_raw_score", "dynotears_raw_score"),
    ("ig_dynotears_family_aware_v0", "dynotears_raw_score"),
    ("ig_dynotears_family_aware_v0", "ig_dynotears_fisher_score_original_scale"),
    ("ig_dynotears_family_aware_optimizer_v0", "ig_dynotears_family_aware_v0"),
    ("ig_dynotears_family_aware_optimizer_v0", "dynotears_raw_score"),
    ("ig_dynotears_family_aware_optimizer_v0", "ig_dynotears_fisher_score_original_scale"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute paired statistical diagnostics for mixed-family benchmark outputs."
    )
    parser.add_argument("--results-dir", default="results/mixed_family_effect_recovery_large30")
    parser.add_argument(
        "--diagnostics-dir",
        default="results/mixed_family_effect_recovery_large30_diagnostics",
    )
    parser.add_argument("--out", default="results/mixed_family_effect_recovery_large30_stats")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def load_metrics(results_dir: str | Path) -> pd.DataFrame:
    path = Path(results_dir) / "aggregate_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    metrics = pd.read_csv(path)
    required = {"case", "regime", "method", *DEFAULT_METRICS}
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"aggregate_metrics.csv is missing columns: {sorted(missing)}")
    return metrics


def _bootstrap_ci(values: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    draws = rng.choice(arr, size=(int(n_boot), arr.size), replace=True)
    means = np.mean(draws, axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def paired_delta_rows(
    metrics: pd.DataFrame,
    comparisons: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    comparisons = DEFAULT_COMPARISONS if comparisons is None else comparisons
    rows: list[dict[str, Any]] = []
    index_cols = ["case", "regime"]
    for metric in DEFAULT_METRICS:
        pivot = metrics.pivot_table(
            index=index_cols,
            columns="method",
            values=metric,
            aggfunc="first",
        )
        for method_a, method_b in comparisons:
            if method_a not in pivot.columns or method_b not in pivot.columns:
                continue
            work = pivot[[method_a, method_b]].dropna().copy()
            for (case, regime), row in work.iterrows():
                value_a = float(row[method_a])
                value_b = float(row[method_b])
                rows.append(
                    {
                        "case": case,
                        "regime": regime,
                        "metric": metric,
                        "method_a": method_a,
                        "method_b": method_b,
                        "value_a": value_a,
                        "value_b": value_b,
                        "delta": value_a - value_b,
                    }
                )
    return pd.DataFrame(rows)


def summarize_deltas(
    deltas: pd.DataFrame,
    bootstrap_samples: int = 2000,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if deltas.empty:
        return pd.DataFrame(), pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for keys, group in deltas.groupby(["regime", "metric", "method_a", "method_b"], dropna=False):
        regime, metric, method_a, method_b = keys
        delta = np.asarray(group["delta"], dtype=float)
        finite = delta[np.isfinite(delta)]
        n = int(finite.size)
        if n == 0:
            continue
        wins = int(np.sum(finite > 0))
        losses = int(np.sum(finite < 0))
        ties = int(np.sum(finite == 0))
        tested = wins + losses
        p_value = float(binomtest(wins, tested, 0.5).pvalue) if tested else float("nan")
        lo, hi = _bootstrap_ci(finite, bootstrap_samples, rng)
        rows.append(
            {
                "scope": "regime",
                "regime": regime,
                "metric": metric,
                "method_a": method_a,
                "method_b": method_b,
                "n_pairs": n,
                "mean_delta": float(np.mean(finite)),
                "median_delta": float(np.median(finite)),
                "ci_lower": lo,
                "ci_upper": hi,
                "win_rate": float(wins / n),
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "sign_test_p_value": p_value,
            }
        )

    for keys, group in deltas.groupby(["metric", "method_a", "method_b"], dropna=False):
        metric, method_a, method_b = keys
        delta = np.asarray(group["delta"], dtype=float)
        finite = delta[np.isfinite(delta)]
        n = int(finite.size)
        if n == 0:
            continue
        wins = int(np.sum(finite > 0))
        losses = int(np.sum(finite < 0))
        ties = int(np.sum(finite == 0))
        tested = wins + losses
        p_value = float(binomtest(wins, tested, 0.5).pvalue) if tested else float("nan")
        lo, hi = _bootstrap_ci(finite, bootstrap_samples, rng)
        rows.append(
            {
                "scope": "overall",
                "regime": "ALL",
                "metric": metric,
                "method_a": method_a,
                "method_b": method_b,
                "n_pairs": n,
                "mean_delta": float(np.mean(finite)),
                "median_delta": float(np.median(finite)),
                "ci_lower": lo,
                "ci_upper": hi,
                "win_rate": float(wins / n),
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "sign_test_p_value": p_value,
            }
        )
    summary = pd.DataFrame(rows)
    ci = summary[
        [
            "scope",
            "regime",
            "metric",
            "method_a",
            "method_b",
            "mean_delta",
            "ci_lower",
            "ci_upper",
            "n_pairs",
        ]
    ].copy()
    return summary, ci


def method_rank_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for metric in DEFAULT_METRICS:
        for regime, group in metrics.groupby("regime", dropna=False):
            means = (
                group.groupby("method", dropna=False)[metric]
                .mean()
                .sort_values(ascending=False)
                .reset_index()
            )
            for rank, row in enumerate(means.itertuples(index=False), start=1):
                rows.append(
                    {
                        "scope": "regime",
                        "regime": regime,
                        "metric": metric,
                        "rank": rank,
                        "method": row.method,
                        "mean_value": float(getattr(row, metric)),
                    }
                )
        means = (
            metrics.groupby("method", dropna=False)[metric]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
        )
        for rank, row in enumerate(means.itertuples(index=False), start=1):
            rows.append(
                {
                    "scope": "overall",
                    "regime": "ALL",
                    "metric": metric,
                    "rank": rank,
                    "method": row.method,
                    "mean_value": float(getattr(row, metric)),
                }
            )
    return pd.DataFrame(rows)


def _table(df: pd.DataFrame) -> str:
    if df.empty:
        return "No rows."
    return "```text\n" + df.to_string(index=False) + "\n```"


def write_report(out: Path, summary: pd.DataFrame, ranks: pd.DataFrame) -> None:
    primary = summary[
        (summary["scope"] == "overall")
        & (summary["metric"] == "oracle_spearman_true_edges")
        & (summary["method_a"] == "ig_dynotears_fisher_score_original_scale")
        & (summary["method_b"] == "dynotears_raw_score")
    ]
    selected = summary[
        (summary["scope"] == "overall")
        & (summary["metric"].isin(["auprc", "oracle_spearman_true_edges", "strong_effect_auprc"]))
    ].sort_values(["metric", "mean_delta"], ascending=[True, False])
    top_ranks = ranks[
        (ranks["scope"] == "overall")
        & (ranks["metric"].isin(["auprc", "oracle_spearman_true_edges", "strong_effect_auprc"]))
        & (ranks["rank"] <= 5)
    ]
    lines = [
        "# Mixed-family statistical report",
        "",
        "## Primary Comparison",
        "",
        _table(primary.round(6)),
        "",
        "## Overall Paired Deltas",
        "",
        _table(selected.round(6)),
        "",
        "## Overall Method Ranks",
        "",
        _table(top_ranks.round(6)),
        "",
        "## Interpretation",
        "",
    ]
    if not primary.empty:
        row = primary.iloc[0]
        ci_crosses_zero = float(row["ci_lower"]) <= 0 <= float(row["ci_upper"])
        if float(row["mean_delta"]) > 0 and not ci_crosses_zero:
            lines.append(
                "- Original-scale Fisher has a positive paired true-edge effect-ranking delta with a bootstrap CI above zero."
            )
        elif float(row["mean_delta"]) > 0:
            lines.append(
                "- Original-scale Fisher has a positive mean true-edge effect-ranking delta, but the bootstrap CI overlaps zero."
            )
        else:
            lines.append(
                "- Original-scale Fisher does not improve true-edge effect ranking in the primary paired comparison."
            )
    lines.extend(
        [
            "- Interpret `auprc` as graph recovery.",
            "- Interpret `oracle_spearman_true_edges` as causal effect ranking.",
            "- Interpret `strong_effect_auprc` as the backward-compatible CSV name for EffectWeightedAUPRC.",
            "- This report uses saved CSVs only; it does not rerun models.",
        ]
    )
    (out / "statistical_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(
    results_dir: str | Path,
    diagnostics_dir: str | Path,
    out_dir: str | Path,
    bootstrap_samples: int = 2000,
    seed: int = 123,
) -> None:
    del diagnostics_dir
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(results_dir)
    deltas = paired_delta_rows(metrics)
    summary, ci = summarize_deltas(deltas, bootstrap_samples=bootstrap_samples, seed=seed)
    ranks = method_rank_summary(metrics)

    deltas.to_csv(out / "paired_deltas.csv", index=False)
    ci.to_csv(out / "bootstrap_ci.csv", index=False)
    summary.to_csv(out / "regime_pairwise_tests.csv", index=False)
    ranks.to_csv(out / "method_rank_summary.csv", index=False)
    write_report(out, summary, ranks)
    print(f"Saved mixed-family statistical report to: {out}")


def main() -> None:
    args = parse_args()
    analyze(
        args.results_dir,
        args.diagnostics_dir,
        args.out,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
