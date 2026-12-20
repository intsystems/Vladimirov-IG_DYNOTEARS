from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from ig_dynotears.baselines import BASELINE_REGISTRY, BaselineResult
from ig_dynotears.datasets.causaldynamics import iter_causaldynamics
from ig_dynotears.datasets.dream4 import iter_dream4
from ig_dynotears.datasets.timegraph import iter_timegraph
from ig_dynotears.experiments.common import save_yaml, str_to_bool
from ig_dynotears.metrics import evaluate_summary_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run causal baseline comparison benchmarks.")
    parser.add_argument("--dataset", choices=["causaldynamics", "timegraph", "dream4"], required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--methods", nargs="+", default=list(BASELINE_REGISTRY))
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--pattern", default="*.nc")
    parser.add_argument("--dataset-ids", nargs="*", default=None)
    parser.add_argument("--max-files-per-id", type=int, default=None)
    parser.add_argument("--max-lag", type=int, default=1)
    parser.add_argument("--lambda-l1", type=float, default=0.01)
    parser.add_argument("--threshold-grid", type=float, nargs="+", default=[0.01, 0.03, 0.05, 0.1])
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--include-contemporaneous", type=str_to_bool, default=False)
    parser.add_argument("--use-fisher-score", type=str_to_bool, default=True)
    parser.add_argument("--missing-policy", default="ffill")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-outer-iter", type=int, default=8)
    parser.add_argument("--ridge-alpha", type=float, default=1e-3)
    parser.add_argument("--pc-alpha", type=float, default=0.2)
    parser.add_argument("--te-history", type=int, default=1)
    parser.add_argument("--te-bins", type=int, default=6)
    parser.add_argument("--include-hidden", type=str_to_bool, default=False)
    return parser.parse_args()


def _load_bundles(args: argparse.Namespace):
    if args.dataset == "causaldynamics":
        return iter_causaldynamics(args.data_dir, max_files=args.max_files, pattern=args.pattern)
    if args.dataset == "dream4":
        return iter_dream4(args.data_dir, max_files=args.max_files, size=100)
    return iter_timegraph(
        args.data_dir,
        dataset_ids=args.dataset_ids,
        max_files_per_id=args.max_files_per_id,
        include_hidden=bool(args.include_hidden),
    )


def _run_method(method: str, bundle: Any, args: argparse.Namespace) -> BaselineResult:
    if method not in BASELINE_REGISTRY:
        raise ValueError(f"Unknown method: {method}")
    common = {
        "X": bundle.X,
        "variable_names": bundle.variable_names,
        "max_lag": args.max_lag,
        "missing_policy": args.missing_policy,
    }
    if method == "ig_dynotears":
        return BASELINE_REGISTRY[method](
            **common,
            lambda_l1=args.lambda_l1,
            threshold=args.threshold,
            include_contemporaneous=args.include_contemporaneous,
            use_fisher_score=args.use_fisher_score,
            max_iter=args.max_iter,
            max_outer_iter=args.max_outer_iter,
        )
    if method in {
        "ig_dynotears_fisher_score",
        "ig_dynotears_raw_score",
        "ig_dynotears_fisher_score_original_scale",
        "ig_dynotears_fisher_score_no_standardize",
        "ig_dynotears_fisher_penalty_off",
        "ig_dynotears_fisher_penalty_off_no_standardize",
        "ig_dynotears_two_stage_fisher",
        "dynotears_raw_score",
        "dynotears_raw_score_no_standardize",
        "dynotears_vanilla_no_standardize",
    }:
        return BASELINE_REGISTRY[method](
            **common,
            lambda_l1=args.lambda_l1,
            threshold=args.threshold,
            include_contemporaneous=args.include_contemporaneous,
            max_iter=args.max_iter,
            max_outer_iter=args.max_outer_iter,
        )
    if method in {"ig_dynotears_family_aware_v0", "ig_dynotears_family_aware_optimizer_v0"}:
        families = bundle.metadata.get("families")
        if families is None:
            families = ["gaussian"] * bundle.X.shape[-1]
        if method == "ig_dynotears_family_aware_v0":
            return BASELINE_REGISTRY[method](
                **common,
                families=families,
                ridge_alpha=args.ridge_alpha,
                max_iter=args.max_iter,
            )
        return BASELINE_REGISTRY[method](
            **common,
            families=families,
            lambda_l1=args.lambda_l1,
            max_iter=args.max_iter,
        )
    if method == "dynotears_vanilla":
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
    if method in {"pcmci", "pcmci_plus"}:
        return BASELINE_REGISTRY[method](**common, pc_alpha=args.pc_alpha)
    if method == "transfer_entropy":
        return BASELINE_REGISTRY[method](
            **common,
            history=args.te_history,
            n_bins=args.te_bins,
        )
    return BASELINE_REGISTRY[method](**common)


def _metrics_row(
    result: BaselineResult,
    bundle: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "dataset": args.dataset,
        "case": bundle.name,
        "method": result.method,
        "runtime_sec": result.runtime_sec,
        **result.metadata,
    }
    true_adj = bundle.true_summary_adj
    if true_adj is not None and true_adj.shape == result.scores.shape:
        row.update(evaluate_summary_graph(result.scores, true_adj, thresholds=args.threshold_grid))
        row["metrics_available"] = True
    else:
        row["metrics_available"] = False
    return row


def _write_outputs(rows: list[dict[str, Any]], edge_rows: list[dict[str, Any]], out: Path) -> None:
    metrics = pd.DataFrame(rows)
    edges = pd.DataFrame(edge_rows)
    metrics.to_csv(out / "aggregate_metrics.csv", index=False)
    edges.to_csv(out / "edge_scores.csv", index=False)
    if metrics.empty:
        leaderboard = metrics
    else:
        sort_cols = [c for c in ["auprc", "auroc", "best_f1"] if c in metrics.columns]
        leaderboard = (
            metrics.sort_values(sort_cols, ascending=False, na_position="last")
            if sort_cols
            else metrics
        )
    leaderboard.to_csv(out / "leaderboard.csv", index=False)

    if not metrics.empty and "auprc" in metrics.columns:
        by_method = (
            metrics.groupby("method", dropna=False)
            .agg(
                cases=("case", "nunique"),
                rows=("case", "size"),
                auprc_mean=("auprc", "mean"),
                auprc_median=("auprc", "median"),
                auroc_mean=("auroc", "mean"),
                best_f1_mean=("best_f1", "mean"),
                shd_mean=("shd", "mean"),
                runtime_sec_mean=("runtime_sec", "mean"),
            )
            .reset_index()
            .sort_values(["auprc_mean", "auroc_mean"], ascending=False, na_position="last")
        )
        by_method.to_csv(out / "method_summary.csv", index=False)


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_yaml(out / "config.yaml", vars(args))

    bundles = _load_bundles(args)
    if not bundles:
        raise RuntimeError(f"No {args.dataset} cases found.")

    rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for bundle in bundles:
        if bundle.X.size == 0:
            skipped.append({"case": bundle.name, "reason": bundle.metadata.get("load_error", "empty")})
            continue
        for method in args.methods:
            try:
                result = _run_method(method, bundle, args)
                rows.append(_metrics_row(result, bundle, args))
                edge_rows.extend(result.edge_rows(bundle.name))
            except Exception as exc:
                skipped.append({"case": bundle.name, "method": method, "reason": str(exc)})

    _write_outputs(rows, edge_rows, out)
    save_yaml(out / "skipped.yaml", skipped)

    summary_path = out / "method_summary.csv"
    if summary_path.exists():
        print(pd.read_csv(summary_path).to_string(index=False))
    print(f"Saved baseline comparison to: {out}")
    if skipped:
        print(f"Skipped/failed runs: {len(skipped)}; see {out / 'skipped.yaml'}")


if __name__ == "__main__":
    main()
