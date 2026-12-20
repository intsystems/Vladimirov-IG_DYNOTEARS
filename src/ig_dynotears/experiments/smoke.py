from __future__ import annotations

import argparse
from pathlib import Path

from ig_dynotears.datasets.synthetic import generate_synthetic_var
from ig_dynotears.experiments.common import run_one_model, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a synthetic IG-DYNOTEARS smoke experiment.")
    parser.add_argument("--out", default="results/smoke")
    parser.add_argument("--n-points", type=int, default=300)
    parser.add_argument("--n-vars", type=int, default=5)
    parser.add_argument("--max-lag", type=int, default=2)
    parser.add_argument("--lambda-l1", type=float, default=0.01)
    parser.add_argument("--include-contemporaneous", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    data = generate_synthetic_var(
        n_points=args.n_points, n_vars=args.n_vars, max_lag=args.max_lag, seed=args.seed
    )
    thresholds = [0.001, 0.003, 0.01, 0.03, 0.05, 0.1]
    metrics = run_one_model(
        data.X,
        data.true_summary_adj,
        data.variable_names,
        out,
        max_lag=args.max_lag,
        lambda_l1=args.lambda_l1,
        threshold_grid=thresholds,
        include_contemporaneous=args.include_contemporaneous,
        use_fisher_score=True,
        max_iter=80,
        max_outer_iter=6,
    )
    save_json(out / "true_graph.json", {"summary_adj": data.true_summary_adj, "coefficients": data.coefficients})
    print("IG-DYNOTEARS smoke metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print(f"Saved outputs to: {out}")


if __name__ == "__main__":
    main()
