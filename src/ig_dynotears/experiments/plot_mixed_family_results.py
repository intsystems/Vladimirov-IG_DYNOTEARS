from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FOCAL_METHODS = [
    "ig_dynotears_fisher_score_original_scale",
    "ig_dynotears_fisher_score",
    "ig_dynotears_fisher_score_no_standardize",
    "dynotears_raw_score",
    "conditional_var_granger",
    "kl_gain_post_selection",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create paper-oriented figures from mixed-family benchmark CSVs."
    )
    parser.add_argument("--results-dir", default="results/mixed_family_effect_recovery_large30")
    parser.add_argument("--stats-dir", default="results/mixed_family_effect_recovery_large30_stats")
    parser.add_argument("--out", default="results/mixed_family_effect_recovery_large30_figures")
    return parser.parse_args()


def _read_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def _save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=180)
    plt.close(fig)


def _friendly(label: str) -> str:
    return (
        label.replace("ig_dynotears_", "IG ")
        .replace("dynotears_", "DYN ")
        .replace("conditional_var_granger", "VAR-Granger")
        .replace("kl_gain_post_selection", "KL gain")
        .replace("_", " ")
    )


def _bar_by_method(metrics: pd.DataFrame, metric: str, title: str, out: Path, name: str) -> None:
    work = (
        metrics[metrics["method"].isin(FOCAL_METHODS)]
        .groupby("method", dropna=False)[metric]
        .mean()
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(range(len(work)), work.values, color="#4C78A8")
    ax.set_xticks(range(len(work)))
    ax.set_xticklabels([_friendly(x) for x in work.index], rotation=35, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, out, name)


def _effect_heatmap(summary: pd.DataFrame, out: Path) -> None:
    work = summary[summary["method"].isin(FOCAL_METHODS)].pivot_table(
        index="method",
        columns="regime",
        values="oracle_spearman_true_edges_mean",
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(10, 4.8))
    image = ax.imshow(work.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(work.shape[1]))
    ax.set_xticklabels(work.columns, rotation=25, ha="right")
    ax.set_yticks(range(work.shape[0]))
    ax.set_yticklabels([_friendly(x) for x in work.index])
    ax.set_title("True-edge oracle Spearman by regime and method")
    for r in range(work.shape[0]):
        for c in range(work.shape[1]):
            val = work.values[r, c]
            if np.isfinite(val):
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(image, ax=ax, label="oracle_spearman_true_edges")
    _save(fig, out, "regime_method_effect_heatmap")


def _delta_by_regime(stats: pd.DataFrame, out: Path) -> None:
    work = stats[
        (stats["scope"] == "regime")
        & (stats["metric"] == "oracle_spearman_true_edges")
        & (stats["method_a"] == "ig_dynotears_fisher_score_original_scale")
        & (stats["method_b"] == "dynotears_raw_score")
    ].copy()
    work = work.sort_values("regime")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    yerr = np.vstack(
        [
            work["mean_delta"].to_numpy() - work["ci_lower"].to_numpy(),
            work["ci_upper"].to_numpy() - work["mean_delta"].to_numpy(),
        ]
    )
    ax.bar(range(len(work)), work["mean_delta"], color="#59A14F", yerr=yerr, capsize=4)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xticks(range(len(work)))
    ax.set_xticklabels(work["regime"], rotation=25, ha="right")
    ax.set_ylabel("paired delta")
    ax.set_title("Original-scale Fisher minus raw: true-edge oracle Spearman")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, out, "fisher_vs_raw_delta_by_regime")


def _s6_scatter(edges: pd.DataFrame, out: Path) -> None:
    methods = ["ig_dynotears_fisher_score_original_scale", "dynotears_raw_score"]
    work = edges[
        (edges["regime"] == "S6_anti_coefficient_effect")
        & (edges["is_edge"] > 0)
        & (edges["method"].isin(methods))
    ].copy()
    if work.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, method in zip(axes, methods, strict=True):
        group = work[work["method"] == method]
        if len(group) > 3000:
            group = group.sample(3000, random_state=0)
        ax.scatter(group["oracle_kl_effect"], group["score"], s=8, alpha=0.25)
        ax.set_title(_friendly(method))
        ax.set_xlabel("oracle KL/Fisher effect")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("predicted score")
    fig.suptitle("S6 true-edge score vs oracle effect")
    _save(fig, out, "s6_true_edge_score_vs_oracle")


def _s6_rank_plot(edges: pd.DataFrame, out: Path) -> None:
    methods = ["dynotears_raw_score", "ig_dynotears_fisher_score_original_scale"]
    work = edges[
        (edges["regime"] == "S6_anti_coefficient_effect")
        & (edges["is_edge"] > 0)
        & (edges["method"].isin(methods))
    ].copy()
    if work.empty:
        return

    ranked_parts: list[pd.DataFrame] = []
    for (_, method), group in work.groupby(["case", "method"], dropna=False):
        ranked = group.copy()
        ranked["oracle_rank"] = ranked["oracle_kl_effect"].rank(
            method="average", ascending=False
        )
        ranked["method_rank"] = ranked["score"].rank(method="average", ascending=False)
        ranked_parts.append(ranked)
    ranked_all = pd.concat(ranked_parts, ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    max_rank = float(
        max(ranked_all["oracle_rank"].max(), ranked_all["method_rank"].max())
    )
    for ax, method in zip(axes, methods, strict=True):
        group = ranked_all[ranked_all["method"] == method]
        if len(group) > 3500:
            group = group.sample(3500, random_state=0)
        rho = group["oracle_rank"].corr(group["method_rank"], method="spearman")
        ax.scatter(group["oracle_rank"], group["method_rank"], s=8, alpha=0.22)
        ax.plot([1, max_rank], [1, max_rank], color="black", linewidth=1, alpha=0.65)
        ax.set_title(f"{_friendly(method)}\nrank Spearman={rho:.3f}")
        ax.set_xlabel("oracle effect rank")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("method score rank")
    fig.suptitle("S6 oracle rank vs method rank for true edges")
    _save(fig, out, "s6_oracle_rank_vs_method_rank")


def _tradeoff(metrics: pd.DataFrame, out: Path) -> None:
    work = (
        metrics[metrics["method"].isin(FOCAL_METHODS)]
        .groupby("method", dropna=False)
        .agg(
            auprc=("auprc", "mean"),
            effect=("oracle_spearman_true_edges", "mean"),
        )
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(work["auprc"], work["effect"], s=70, color="#E15759")
    for row in work.itertuples(index=False):
        ax.annotate(_friendly(row.method), (row.auprc, row.effect), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("graph-recovery AUPRC")
    ax.set_ylabel("true-edge oracle Spearman")
    ax.set_title("Graph recovery vs causal effect ranking")
    ax.grid(alpha=0.25)
    _save(fig, out, "support_vs_effect_tradeoff")


def plot(results_dir: str | Path, stats_dir: str | Path, out_dir: str | Path) -> None:
    root = Path(results_dir)
    stats_root = Path(stats_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics = _read_required(root / "aggregate_metrics.csv")
    summary = _read_required(root / "effect_recovery_summary.csv")
    edges = _read_required(root / "edge_scores.csv")
    stats = _read_required(stats_root / "regime_pairwise_tests.csv")

    _bar_by_method(metrics, "auprc", "Binary graph-support AUPRC", out, "support_auprc_by_method")
    _bar_by_method(
        metrics,
        "oracle_spearman_true_edges",
        "Distributional-effect ranking among true edges",
        out,
        "effect_spearman_by_method",
    )
    _bar_by_method(
        metrics,
        "strong_effect_auprc",
        "Strong-effect graph AUPRC",
        out,
        "strong_effect_auprc_by_method",
    )
    _effect_heatmap(summary, out)
    _delta_by_regime(stats, out)
    _s6_scatter(edges, out)
    _s6_rank_plot(edges, out)
    _tradeoff(metrics, out)
    print(f"Saved mixed-family figures to: {out}")


def main() -> None:
    args = parse_args()
    plot(args.results_dir, args.stats_dir, args.out)


if __name__ == "__main__":
    main()
