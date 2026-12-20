from __future__ import annotations

import argparse
from pathlib import Path

from ig_dynotears.datasets.causaldynamics import iter_causaldynamics
from ig_dynotears.experiments.common import run_one_model, save_yaml, str_to_bool, write_leaderboard


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run IG-DYNOTEARS on CausalDynamics .nc files.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="results/causaldynamics")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--pattern", default="*.nc")
    parser.add_argument("--max-lag", type=int, default=1)
    parser.add_argument("--lambda-grid", type=float, nargs="+", default=[0.001, 0.01, 0.05, 0.1])
    parser.add_argument("--threshold-grid", type=float, nargs="+", default=[0.01, 0.03, 0.05, 0.1])
    parser.add_argument("--include-contemporaneous", type=str_to_bool, default=False)
    parser.add_argument("--use-fisher-score", type=str_to_bool, default=True)
    parser.add_argument("--missing-policy", default="ffill")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-outer-iter", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_yaml(out / "config.yaml", vars(args))
    bundles = iter_causaldynamics(args.data_dir, max_files=args.max_files, pattern=args.pattern)
    if not bundles:
        raise RuntimeError("No CausalDynamics .nc files found.")
    rows = []
    skipped = []
    for bundle in bundles:
        if bundle.X.size == 0:
            skipped.append({"case": bundle.name, "reason": bundle.metadata.get("load_error", "empty")})
            continue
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
                metrics.update({"case": bundle.name})
                rows.append(metrics)
            except Exception as exc:
                skipped.append({"case": bundle.name, "lambda_l1": float(lam), "reason": str(exc)})
    leaderboard = write_leaderboard(rows, out)
    save_yaml(out / "skipped.yaml", skipped)
    if not leaderboard.empty:
        print(leaderboard.head(10).to_string(index=False))
    print(f"Saved CausalDynamics results to: {out}")
    if skipped:
        print(f"Skipped/failed runs: {len(skipped)}; see {out / 'skipped.yaml'}")


if __name__ == "__main__":
    main()
