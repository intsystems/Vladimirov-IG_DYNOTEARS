from __future__ import annotations

import argparse
from pathlib import Path

from ig_dynotears.datasets.timegraph import iter_timegraph
from ig_dynotears.experiments.common import run_one_model, save_yaml, str_to_bool, write_leaderboard


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run IG-DYNOTEARS on TimeGraph CSV datasets.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="results/timegraph")
    parser.add_argument("--dataset-ids", nargs="*", default=None)
    parser.add_argument("--max-files-per-id", type=int, default=None)
    parser.add_argument("--max-lag", type=int, default=3)
    parser.add_argument("--lambda-grid", type=float, nargs="+", default=[0.001, 0.01, 0.05, 0.1])
    parser.add_argument("--threshold-grid", type=float, nargs="+", default=[0.01, 0.03, 0.05, 0.1])
    parser.add_argument("--include-contemporaneous", type=str_to_bool, default=False)
    parser.add_argument("--use-fisher-score", type=str_to_bool, default=True)
    parser.add_argument("--include-hidden", type=str_to_bool, default=False)
    parser.add_argument("--missing-policy", default="ffill")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-outer-iter", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_yaml(out / "config.yaml", vars(args))
    bundles = iter_timegraph(
        args.data_dir,
        dataset_ids=args.dataset_ids,
        max_files_per_id=args.max_files_per_id,
        include_hidden=bool(args.include_hidden),
    )
    if not bundles:
        raise RuntimeError("No TimeGraph CSV files found.")
    rows = []
    skipped = []
    for bundle in bundles:
        if bundle.X.size == 0:
            skipped.append({"case": bundle.name, "reason": bundle.metadata.get("load_error", "empty")})
            continue
        if bundle.true_summary_adj is None:
            skipped.append({"case": bundle.name, "reason": "ground truth unavailable"})
        for lam in args.lambda_grid:
            case_dir = out / bundle.name / f"lambda_{lam:g}"
            try:
                metrics = run_one_model(
                    bundle.X,
                    bundle.true_summary_adj,
                    bundle.variable_names,
                    case_dir,
                    max_lag=args.max_lag,
                    lambda_l1=float(lam),
                    threshold_grid=list(args.threshold_grid),
                    include_contemporaneous=bool(args.include_contemporaneous),
                    use_fisher_score=bool(args.use_fisher_score),
                    missing_policy=args.missing_policy,
                    max_iter=args.max_iter,
                    max_outer_iter=args.max_outer_iter,
                )
                metrics.update({"case": bundle.name, "ground_truth": bundle.true_summary_adj is not None})
                rows.append(metrics)
            except Exception as exc:
                skipped.append({"case": bundle.name, "lambda_l1": float(lam), "reason": str(exc)})
    leaderboard = write_leaderboard(rows, out)
    save_yaml(out / "skipped.yaml", skipped)
    if not leaderboard.empty:
        print(leaderboard.head(10).to_string(index=False))
    print(f"Saved TimeGraph results to: {out}")
    if skipped:
        print(f"Skipped/warned runs: {len(skipped)}; see {out / 'skipped.yaml'}")


if __name__ == "__main__":
    main()
