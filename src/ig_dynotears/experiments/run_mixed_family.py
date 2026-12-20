from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ig_dynotears.baselines import BASELINE_REGISTRY, BaselineResult
from ig_dynotears.datasets.synthetic import MixedFamilyDBN, generate_mixed_family_dbn
from ig_dynotears.experiments.common import save_yaml, str_to_bool
from ig_dynotears.metrics import (
    effect_ranking_metrics,
    evaluate_strong_effect_graph,
    evaluate_summary_graph,
    off_diagonal_spearman,
)


DEFAULT_REGIMES = [
    "S0_gaussian_sanity",
    "S1_unequal_scale_gaussian",
    "S2_mixed_family",
    "S3_distributional_effect_equalized",
    "S4_coefficient_equalized",
    "S5_context_shift",
    "S6_anti_coefficient_effect",
]

DEFAULT_METHODS = [
    "ig_dynotears_fisher_score",
    "dynotears_raw_score",
    "ig_dynotears_fisher_penalty_off",
    "kl_gain_post_selection",
    "conditional_var_granger",
    "pcmci",
    "pcmci_plus",
    "transfer_entropy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the mixed-family IG-DYNOTEARS novelty benchmark."
    )
    parser.add_argument("--out", default="results/mixed_family_novelty")
    parser.add_argument("--regimes", nargs="+", default=DEFAULT_REGIMES)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--n-graphs", type=int, default=50)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--n-vars", type=int, default=8)
    parser.add_argument("--max-lag", type=int, default=2)
    parser.add_argument("--n-edges", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lambda-l1", type=float, default=0.01)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--threshold-grid", type=float, nargs="+", default=[0.01, 0.03, 0.05, 0.1])
    parser.add_argument("--include-contemporaneous", type=str_to_bool, default=False)
    parser.add_argument("--missing-policy", default="ffill")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-outer-iter", type=int, default=8)
    parser.add_argument("--ridge-alpha", type=float, default=1e-3)
    parser.add_argument("--pc-alpha", type=float, default=0.2)
    parser.add_argument("--te-history", type=int, default=1)
    parser.add_argument("--te-bins", type=int, default=6)
    return parser.parse_args()


def _run_method(method: str, data: MixedFamilyDBN, args: argparse.Namespace) -> BaselineResult:
    if method not in BASELINE_REGISTRY:
        raise ValueError(f"Unknown method: {method}")
    common = {
        "X": data.X,
        "variable_names": data.variable_names,
        "max_lag": args.max_lag,
        "missing_policy": args.missing_policy,
    }
    if method in {
        "ig_dynotears",
        "ig_dynotears_fisher_score",
        "ig_dynotears_raw_score",
        "ig_dynotears_fisher_score_original_scale",
        "ig_dynotears_fisher_score_no_standardize",
        "ig_dynotears_fisher_penalty_off",
        "ig_dynotears_fisher_penalty_off_no_standardize",
        "ig_dynotears_two_stage_fisher",
        "dynotears_vanilla",
        "dynotears_vanilla_no_standardize",
        "dynotears_raw_score",
        "dynotears_raw_score_no_standardize",
    }:
        return BASELINE_REGISTRY[method](
            **common,
            lambda_l1=args.lambda_l1,
            threshold=args.threshold,
            include_contemporaneous=args.include_contemporaneous,
            max_iter=args.max_iter,
            max_outer_iter=args.max_outer_iter,
        )
    if method in {"conditional_var_granger", "kl_gain_post_selection"}:
        return BASELINE_REGISTRY[method](**common, ridge_alpha=args.ridge_alpha)
    if method == "ig_dynotears_family_aware_v0":
        return BASELINE_REGISTRY[method](
            **common,
            families=data.families,
            ridge_alpha=args.ridge_alpha,
            max_iter=args.max_iter,
        )
    if method == "ig_dynotears_family_aware_optimizer_v0":
        return BASELINE_REGISTRY[method](
            **common,
            families=data.families,
            lambda_l1=args.lambda_l1,
            max_iter=args.max_iter,
        )
    if method in {"pcmci", "pcmci_plus"}:
        return BASELINE_REGISTRY[method](**common, pc_alpha=args.pc_alpha)
    if method == "transfer_entropy":
        return BASELINE_REGISTRY[method](
            **common,
            history=args.te_history,
            n_bins=args.te_bins,
        )
    return BASELINE_REGISTRY[method](**common)


def _case_name(regime: str, graph_idx: int) -> str:
    return f"{regime}__graph_{graph_idx:04d}"


def _edge_rows(
    data: MixedFamilyDBN,
    result: BaselineResult,
    case: str,
    regime: str,
) -> list[dict[str, Any]]:
    oracle_summary = np.max(data.oracle_effect, axis=0)
    true_adj = data.true_summary_adj
    rows = []
    for row in result.edge_rows(case):
        i = result.variable_names.index(row["source"])
        j = result.variable_names.index(row["target"])
        row.update(
            {
                "regime": regime,
                "oracle_kl_effect": float(oracle_summary[i, j]),
                "is_edge": int(true_adj[i, j] > 0),
                "target_family": data.families[j],
            }
        )
        rows.append(row)
    return rows


def _method_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics
    grouped = (
        metrics.groupby(["regime", "method"], dropna=False)
        .agg(
            cases=("case", "nunique"),
            auprc_mean=("auprc", "mean"),
            auroc_mean=("auroc", "mean"),
            best_f1_mean=("best_f1", "mean"),
            precision_at_true_edges_mean=("precision_at_true_edges", "mean"),
            shd_mean=("shd", "mean"),
            oracle_spearman_mean=("oracle_spearman", "mean"),
            oracle_spearman_true_edges_mean=("oracle_spearman_true_edges", "mean"),
            strong_effect_auprc_mean=("strong_effect_auprc", "mean"),
            ndcg_effect_at_true_edges_mean=("ndcg_effect_at_true_edges", "mean"),
            runtime_sec_mean=("runtime_sec", "mean"),
        )
        .reset_index()
        .sort_values(
            ["regime", "auprc_mean", "oracle_spearman_true_edges_mean"],
            ascending=[True, False, False],
        )
    )
    return grouped


def _effect_recovery_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics
    effect_cols = [
        "oracle_spearman_true_edges",
        "oracle_kendall_true_edges",
        "ndcg_effect_at_true_edges",
        "effect_mass_at_true_edges",
        "effect_regret_at_true_edges",
        "strong_effect_auprc",
        "strong_effect_auroc",
        "strong_effect_best_f1",
    ]
    present = [col for col in effect_cols if col in metrics.columns]
    agg_spec: dict[str, tuple[str, str]] = {"cases": ("case", "nunique")}
    for col in present:
        agg_spec[f"{col}_mean"] = (col, "mean")
    return (
        metrics.groupby(["regime", "method"], dropna=False)
        .agg(**agg_spec)
        .reset_index()
        .sort_values(
            ["regime", "oracle_spearman_true_edges_mean", "strong_effect_auprc_mean"],
            ascending=[True, False, False],
        )
    )


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_yaml(out / "config.yaml", vars(args))

    metric_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    score_oracle_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    case_counter = 0
    for regime in args.regimes:
        for graph_idx in range(args.n_graphs):
            seed = int(args.seed + case_counter)
            case = _case_name(regime, graph_idx)
            data = generate_mixed_family_dbn(
                regime=regime,
                n_points=args.n_points,
                n_vars=args.n_vars,
                max_lag=args.max_lag,
                n_edges=args.n_edges,
                seed=seed,
            )
            oracle_frame = data.oracle_edge_effects_frame()
            oracle_frame.insert(0, "case", case)
            oracle_frame.insert(1, "regime", regime)
            oracle_rows.extend(oracle_frame.to_dict("records"))
            oracle_summary = np.max(data.oracle_effect, axis=0)

            for method in args.methods:
                try:
                    result = _run_method(method, data, args)
                    metrics = evaluate_summary_graph(
                        result.scores,
                        data.true_summary_adj,
                        thresholds=args.threshold_grid,
                    )
                    oracle_spearman = off_diagonal_spearman(result.scores, oracle_summary)
                    effect_metrics = effect_ranking_metrics(
                        result.scores,
                        oracle_summary,
                        data.true_summary_adj,
                    )
                    strong_effect_metrics = evaluate_strong_effect_graph(
                        result.scores,
                        oracle_summary,
                        data.true_summary_adj,
                        quantile=0.75,
                        thresholds=args.threshold_grid,
                    )
                    row = {
                        "case": case,
                        "regime": regime,
                        "method": result.method,
                        "runtime_sec": result.runtime_sec,
                        "oracle_spearman": oracle_spearman,
                        "oracle_spearman_all_edges": oracle_spearman,
                        "families": ",".join(data.families),
                        **result.metadata,
                        **metrics,
                        **effect_metrics,
                        **strong_effect_metrics,
                    }
                    metric_rows.append(row)
                    edge_rows.extend(_edge_rows(data, result, case, regime))
                    score_oracle_rows.append(
                        {
                            "case": case,
                            "regime": regime,
                            "method": result.method,
                            "oracle_spearman": oracle_spearman,
                            "oracle_spearman_all_edges": oracle_spearman,
                            "oracle_spearman_true_edges": effect_metrics[
                                "oracle_spearman_true_edges"
                            ],
                            "oracle_kendall_true_edges": effect_metrics[
                                "oracle_kendall_true_edges"
                            ],
                            "strong_effect_auprc": strong_effect_metrics[
                                "strong_effect_auprc"
                            ],
                            "auprc": metrics["auprc"],
                            "auroc": metrics["auroc"],
                            "precision_at_true_edges": metrics["precision_at_true_edges"],
                        }
                    )
                except Exception as exc:
                    skipped.append({"case": case, "regime": regime, "method": method, "reason": str(exc)})
            case_counter += 1

    metrics_df = pd.DataFrame(metric_rows)
    edges_df = pd.DataFrame(edge_rows)
    oracle_df = pd.DataFrame(oracle_rows)
    score_oracle_df = pd.DataFrame(score_oracle_rows)
    summary_df = _method_summary(metrics_df)
    effect_summary_df = _effect_recovery_summary(metrics_df)

    metrics_df.to_csv(out / "aggregate_metrics.csv", index=False)
    edges_df.to_csv(out / "edge_scores.csv", index=False)
    oracle_df.to_csv(out / "oracle_edge_effects.csv", index=False)
    score_oracle_df.to_csv(out / "score_vs_oracle_kl.csv", index=False)
    summary_df.to_csv(out / "method_summary.csv", index=False)
    effect_summary_df.to_csv(out / "effect_recovery_summary.csv", index=False)
    if not metrics_df.empty:
        metrics_df.sort_values(["auprc", "oracle_spearman", "auroc"], ascending=False).to_csv(
            out / "leaderboard.csv", index=False
        )
        metrics_df.sort_values(
            ["oracle_spearman_true_edges", "strong_effect_auprc", "ndcg_effect_at_true_edges"],
            ascending=False,
        ).to_csv(out / "effect_recovery_leaderboard.csv", index=False)
    save_yaml(out / "skipped.yaml", skipped)

    if not summary_df.empty:
        print(summary_df.to_string(index=False))
    print(f"Saved mixed-family novelty benchmark to: {out}")
    if skipped:
        print(f"Skipped/failed runs: {len(skipped)}; see {out / 'skipped.yaml'}")


if __name__ == "__main__":
    main()
