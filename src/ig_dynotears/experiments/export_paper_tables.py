from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


FOCAL_METHODS = [
    "ig_dynotears_fisher_score_original_scale",
    "ig_dynotears_fisher_score_no_standardize",
    "ig_dynotears_fisher_score",
    "ig_dynotears_raw_score",
    "dynotears_raw_score",
    "dynotears_vanilla",
    "conditional_var_granger",
    "kl_gain_post_selection",
    "ig_dynotears_family_aware_v0",
    "ig_dynotears_family_aware_optimizer_v0",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export paper-ready mixed-family result tables.")
    parser.add_argument("--large30-dir", default="results/mixed_family_effect_recovery_large30")
    parser.add_argument(
        "--large30-stats", default="results/mixed_family_effect_recovery_large30_stats"
    )
    parser.add_argument("--family-aware-dir", default="results/mixed_family_family_aware_v0")
    parser.add_argument(
        "--family-aware-stats", default="results/mixed_family_family_aware_v0_stats"
    )
    parser.add_argument("--dream4-dir", default="results/dream4_size100_v1_model_comparison")
    parser.add_argument("--out", default="docs/paper/tables")
    return parser.parse_args()


def _read_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def _friendly(label: str) -> str:
    return (
        label.replace("dynotears_raw_score_no_standardize", "DYNOTEARS raw score no-standardize")
        .replace("ig_dynotears_fisher_score_original_scale", "IG-DYNOTEARS Fisher original-scale")
        .replace("ig_dynotears_fisher_score_no_standardize", "IG-DYNOTEARS Fisher no-standardize")
        .replace("ig_dynotears_fisher_score", "IG-DYNOTEARS Fisher")
        .replace("ig_dynotears_raw_score", "IG-DYNOTEARS raw score")
        .replace("ig_dynotears_family_aware_optimizer_v0", "IG-DYNOTEARS family-aware optimizer v0")
        .replace("ig_dynotears_family_aware_v0", "IG-DYNOTEARS family-aware v0")
        .replace("dynotears_raw_score", "DYNOTEARS raw score")
        .replace("dynotears_vanilla", "DYNOTEARS vanilla")
        .replace("conditional_var_granger", "Conditional VAR-Granger")
        .replace("kl_gain_post_selection", "KL-gain post-selection")
    )


def _round_numeric(df: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].round(digits)
    return out


def _markdown_table(df: pd.DataFrame) -> str:
    work = _round_numeric(df)
    headers = list(work.columns)

    def fmt(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            return f"{value:.4f}".rstrip("0").rstrip(".")
        text = str(value)
        try:
            numeric = float(text)
        except ValueError:
            return text
        return f"{numeric:.4f}".rstrip("0").rstrip(".")

    rows = [[fmt(value) for value in row] for row in work.to_numpy()]
    widths = [
        max(len(str(header)), *(len(row[idx]) for row in rows)) if rows else len(str(header))
        for idx, header in enumerate(headers)
    ]
    lines = [
        "| " + " | ".join(str(header).ljust(widths[idx]) for idx, header in enumerate(headers)) + " |",
        "| " + " | ".join("-" * widths[idx] for idx in range(len(headers))) + " |",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(row[idx].ljust(widths[idx]) for idx in range(len(headers))) + " |"
        )
    return "\n".join(lines) + "\n"


def _format_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.4f}".rstrip("0").rstrip(".")
    text = str(value)
    try:
        numeric = float(text)
    except ValueError:
        return text
    if not math.isfinite(numeric):
        return ""
    return f"{numeric:.4f}".rstrip("0").rstrip(".")


def _latex_escape(value: object) -> str:
    text = _format_cell(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _caption_text(title: str) -> str:
    if ". " in title and title.lower().startswith("table "):
        return title.split(". ", 1)[1]
    return title


def _latex_label(stem: str) -> str:
    return "tab:" + stem.replace("_", "-")


def _latex_table(stem: str, title: str, df: pd.DataFrame) -> str:
    work = _round_numeric(df)
    align = "".join(
        "r" if pd.api.types.is_numeric_dtype(work[col]) else "l" for col in work.columns
    )
    headers = " & ".join(_latex_escape(col.replace("_", " ")) for col in work.columns)
    rows = [
        " & ".join(_latex_escape(value) for value in row) + r" \\"
        for row in work.to_numpy()
    ]
    body = "\n".join(rows)
    return (
        "\\begin{table}[H]\n"
        "\\centering\n"
        f"\\caption{{{_latex_escape(_caption_text(title))}}}\n"
        f"\\label{{{_latex_label(stem)}}}\n"
        "\\small\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        f"\\begin{{tabular}}{{{align}}}\n"
        "\\toprule\n"
        f"{headers} \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}\n"
    )


def _write_table(out: Path, stem: str, title: str, df: pd.DataFrame) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rounded = _round_numeric(df)
    rounded.to_csv(out / f"{stem}.csv", index=False)
    body = f"# {title}\n\n" + _markdown_table(rounded)
    (out / f"{stem}.md").write_text(body, encoding="utf-8")
    (out / f"{stem}.tex").write_text(_latex_table(stem, title, rounded), encoding="utf-8")


def _method_means(metrics: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    work = metrics[metrics["method"].isin(FOCAL_METHODS)]
    present = [col for col in columns if col in work.columns]
    if not present:
        return pd.DataFrame({"method": sorted(work["method"].dropna().unique())})
    grouped = work.groupby("method", dropna=False)[present].mean().reset_index()
    grouped["method"] = grouped["method"].map(_friendly)
    return grouped


def _paper_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "metric" in out.columns:
        out["metric"] = out["metric"].replace(
            {
                "auprc": "graph_auprc",
                "auroc": "graph_auroc",
                "oracle_spearman_true_edges": "effect_spearman_true_edges",
                "strong_effect_auprc": "EffectWeightedAUPRC",
            }
        )
    return out.rename(
        columns={
            "auprc": "graph_auprc",
            "auroc": "graph_auroc",
            "oracle_spearman_true_edges": "effect_spearman_true_edges",
            "strong_effect_auprc": "EffectWeightedAUPRC",
        }
    )


def build_tables(
    large30_dir: str | Path,
    large30_stats: str | Path,
    family_aware_dir: str | Path,
    family_aware_stats: str | Path,
    dream4_dir: str | Path | None = None,
) -> dict[str, tuple[str, pd.DataFrame]]:
    large_metrics = _read_required(Path(large30_dir) / "aggregate_metrics.csv")
    large_tests = _read_required(Path(large30_stats) / "regime_pairwise_tests.csv")
    family_metrics = _read_required(Path(family_aware_dir) / "aggregate_metrics.csv")
    family_tests = _read_required(Path(family_aware_stats) / "regime_pairwise_tests.csv")

    support = _method_means(
        large_metrics,
        ["auprc", "auroc", "best_f1", "precision_at_true_edges", "runtime_sec"],
    ).sort_values("auprc", ascending=False)
    effect = _method_means(
        large_metrics,
        [
            "oracle_spearman_true_edges",
            "strong_effect_auprc",
            "ndcg_effect_at_true_edges",
            "effect_mass_at_true_edges",
        ],
    ).sort_values("oracle_spearman_true_edges", ascending=False)

    paired = large_tests[
        (large_tests["scope"] == "overall")
        & (large_tests["metric"].isin(["auprc", "oracle_spearman_true_edges", "strong_effect_auprc"]))
        & (
            (
                (large_tests["method_a"] == "ig_dynotears_fisher_score_original_scale")
                & (large_tests["method_b"] == "dynotears_raw_score")
            )
            | (
                (large_tests["method_a"] == "ig_dynotears_fisher_score")
                & (large_tests["method_b"] == "dynotears_raw_score")
            )
            | (
                (large_tests["method_a"] == "ig_dynotears_fisher_score_no_standardize")
                & (large_tests["method_b"] == "dynotears_raw_score_no_standardize")
            )
        )
    ][
        [
            "metric",
            "method_a",
            "method_b",
            "n_pairs",
            "mean_delta",
            "ci_lower",
            "ci_upper",
            "win_rate",
            "sign_test_p_value",
        ]
    ].copy()
    paired["method_a"] = paired["method_a"].map(_friendly)
    paired["method_b"] = paired["method_b"].map(_friendly)

    regime = large_tests[
        (large_tests["scope"] == "regime")
        & (large_tests["metric"] == "oracle_spearman_true_edges")
        & (large_tests["method_a"] == "ig_dynotears_fisher_score_original_scale")
        & (large_tests["method_b"] == "dynotears_raw_score")
    ][["regime", "n_pairs", "mean_delta", "ci_lower", "ci_upper", "win_rate"]].copy()

    family = _method_means(
        family_metrics,
        [
            "auprc",
            "auroc",
            "oracle_spearman_true_edges",
            "strong_effect_auprc",
            "runtime_sec",
        ],
    ).sort_values("oracle_spearman_true_edges", ascending=False)
    family_summary_rows = []
    for row in family.itertuples(index=False):
        family_summary_rows.append(
            {
                "section": "method mean",
                "label": row.method,
                "auprc": getattr(row, "auprc", ""),
                "auroc": getattr(row, "auroc", ""),
                "oracle_spearman_true_edges": getattr(
                    row, "oracle_spearman_true_edges", ""
                ),
                "strong_effect_auprc": getattr(row, "strong_effect_auprc", ""),
                "runtime_sec": getattr(row, "runtime_sec", ""),
                "mean_delta": "",
                "ci_lower": "",
                "ci_upper": "",
                "win_rate": "",
            }
        )
    family_delta = family_tests[
        (family_tests["scope"] == "overall")
        & (family_tests["metric"] == "oracle_spearman_true_edges")
        & (family_tests["method_a"] == "ig_dynotears_family_aware_v0")
        & (
            (family_tests["method_b"] == "dynotears_raw_score")
            | (family_tests["method_b"] == "ig_dynotears_fisher_score_original_scale")
        )
    ][
        [
            "metric",
            "method_a",
            "method_b",
            "n_pairs",
            "mean_delta",
            "ci_lower",
            "ci_upper",
            "win_rate",
        ]
    ].copy()
    family_delta["method_a"] = family_delta["method_a"].map(_friendly)
    family_delta["method_b"] = family_delta["method_b"].map(_friendly)
    family_delta_rows = []
    for row in family_delta.itertuples(index=False):
        family_delta_rows.append(
            {
                "section": "paired delta",
                "label": f"{row.method_a} - {row.method_b}",
                "auprc": "",
                "auroc": "",
                "oracle_spearman_true_edges": "",
                "strong_effect_auprc": "",
                "runtime_sec": "",
                "mean_delta": row.mean_delta,
                "ci_lower": row.ci_lower,
                "ci_upper": row.ci_upper,
                "win_rate": row.win_rate,
            }
        )
    family_combined = pd.DataFrame([*family_summary_rows, *family_delta_rows])

    tables = {
        "table_1_support_recovery": ("Table 1. Graph recovery", _paper_columns(support)),
        "table_2_effect_recovery": ("Table 2. Causal effect ranking", _paper_columns(effect)),
        "table_3_paired_deltas": ("Table 3. Paired deltas", _paper_columns(paired)),
        "table_4_regime_deltas": ("Table 4. Regime-level primary deltas", _paper_columns(regime)),
        "table_5_family_aware_v0": (
            "Table 5. Family-aware v0 comparison",
            _paper_columns(family_combined),
        ),
    }
    if dream4_dir is not None:
        dream4_path = Path(dream4_dir) / "method_summary.csv"
        if dream4_path.exists():
            dream4 = _read_required(dream4_path)
            dream4_table = dream4[
                [
                    "method",
                    "cases",
                    "auprc_mean",
                    "auroc_mean",
                    "best_f1_mean",
                    "shd_mean",
                    "runtime_sec_mean",
                ]
            ].copy()
            dream4_table["method"] = dream4_table["method"].map(_friendly)
            dream4_table = dream4_table.rename(
                columns={
                    "auprc_mean": "graph_auprc",
                    "auroc_mean": "graph_auroc",
                    "best_f1_mean": "best_f1",
                    "shd_mean": "shd",
                    "runtime_sec_mean": "runtime_sec",
                }
            )
            dream4_table = dream4_table.sort_values(
                ["graph_auprc", "graph_auroc"], ascending=False
            )
            tables["table_6_dream4_size100_graph_recovery"] = (
                "Table 6. DREAM4 Size100 graph recovery",
                dream4_table,
            )
    return tables


def export_tables(
    large30_dir: str | Path,
    large30_stats: str | Path,
    family_aware_dir: str | Path,
    family_aware_stats: str | Path,
    out_dir: str | Path,
    dream4_dir: str | Path | None = None,
) -> None:
    out = Path(out_dir)
    tables = build_tables(
        large30_dir,
        large30_stats,
        family_aware_dir,
        family_aware_stats,
        dream4_dir=dream4_dir,
    )
    for stem, (title, df) in tables.items():
        _write_table(out, stem, title, df)
    print(f"Saved paper tables to: {out}")


def main() -> None:
    args = parse_args()
    export_tables(
        args.large30_dir,
        args.large30_stats,
        args.family_aware_dir,
        args.family_aware_stats,
        args.out,
        dream4_dir=args.dream4_dir,
    )


if __name__ == "__main__":
    main()
