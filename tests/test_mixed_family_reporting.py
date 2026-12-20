from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ig_dynotears.experiments.plot_mixed_family_results import plot
from ig_dynotears.experiments.export_paper_tables import export_tables
from ig_dynotears.experiments.statistical_report_mixed_family import (
    analyze,
    load_metrics,
    paired_delta_rows,
    summarize_deltas,
)


def _write_reporting_fixture(root):
    rows = []
    methods = [
        "ig_dynotears_fisher_score_original_scale",
        "dynotears_raw_score",
        "ig_dynotears_fisher_score",
        "ig_dynotears_raw_score",
        "ig_dynotears_family_aware_v0",
        "ig_dynotears_family_aware_optimizer_v0",
    ]
    for case_idx in range(3):
        for method in methods:
            bonus = 0.1 if method == "ig_dynotears_fisher_score_original_scale" else 0.0
            if method == "ig_dynotears_family_aware_optimizer_v0":
                bonus = 0.06
            if method == "ig_dynotears_family_aware_v0":
                bonus = 0.02
            rows.append(
                {
                    "case": f"c{case_idx}",
                    "regime": "S6_anti_coefficient_effect",
                    "method": method,
                    "auprc": 0.5 + 0.01 * case_idx,
                    "auroc": 0.7 + 0.01 * case_idx,
                    "oracle_spearman_true_edges": 0.4 + bonus + 0.01 * case_idx,
                    "strong_effect_auprc": 0.45 + bonus + 0.01 * case_idx,
                    "ndcg_effect_at_true_edges": 0.6 + bonus,
                    "effect_mass_at_true_edges": 0.3 + bonus,
                    "runtime_sec": 0.01,
                }
            )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(root / "aggregate_metrics.csv", index=False)
    metrics.groupby(["regime", "method"], dropna=False).agg(
        cases=("case", "nunique"),
        oracle_spearman_true_edges_mean=("oracle_spearman_true_edges", "mean"),
        oracle_kendall_true_edges_mean=("oracle_spearman_true_edges", "mean"),
        ndcg_effect_at_true_edges_mean=("ndcg_effect_at_true_edges", "mean"),
        effect_mass_at_true_edges_mean=("effect_mass_at_true_edges", "mean"),
        effect_regret_at_true_edges_mean=("effect_mass_at_true_edges", "mean"),
        strong_effect_auprc_mean=("strong_effect_auprc", "mean"),
        strong_effect_auroc_mean=("strong_effect_auprc", "mean"),
        strong_effect_best_f1_mean=("strong_effect_auprc", "mean"),
    ).reset_index().to_csv(root / "effect_recovery_summary.csv", index=False)

    edge_rows = []
    for case_idx in range(3):
        for method in methods:
            for source, target, is_edge, oracle in [
                ("X0", "X1", 1, 0.8),
                ("X1", "X0", 0, 0.0),
                ("X2", "X1", 1, 0.4),
            ]:
                edge_rows.append(
                    {
                        "case": f"c{case_idx}",
                        "regime": "S6_anti_coefficient_effect",
                        "method": method,
                        "source": source,
                        "target": target,
                        "score": oracle + (0.1 if method.endswith("original_scale") else 0.0),
                        "runtime_sec": 0.01,
                        "oracle_kl_effect": oracle,
                        "is_edge": is_edge,
                        "target_family": "gaussian",
                    }
                )
    pd.DataFrame(edge_rows).to_csv(root / "edge_scores.csv", index=False)


def test_statistical_report_missing_csv_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="aggregate_metrics.csv"):
        load_metrics(tmp_path)


def test_statistical_report_outputs_primary_comparison(tmp_path):
    _write_reporting_fixture(tmp_path)
    metrics = load_metrics(tmp_path)
    deltas = paired_delta_rows(metrics)
    assert {"case", "regime", "metric", "delta"} <= set(deltas.columns)

    summary, ci = summarize_deltas(deltas, bootstrap_samples=20, seed=0)
    assert {"ci_lower", "mean_delta", "ci_upper"} <= set(ci.columns)
    primary = summary[
        (summary["scope"] == "overall")
        & (summary["metric"] == "oracle_spearman_true_edges")
        & (summary["method_a"] == "ig_dynotears_fisher_score_original_scale")
        & (summary["method_b"] == "dynotears_raw_score")
    ]
    assert len(primary) == 1
    assert np.isfinite(primary["sign_test_p_value"].iloc[0])
    optimizer = summary[
        (summary["scope"] == "overall")
        & (summary["metric"] == "oracle_spearman_true_edges")
        & (summary["method_a"] == "ig_dynotears_family_aware_optimizer_v0")
        & (summary["method_b"] == "ig_dynotears_family_aware_v0")
    ]
    assert len(optimizer) == 1
    assert float(optimizer["mean_delta"].iloc[0]) > 0

    out = tmp_path / "stats"
    analyze(tmp_path, tmp_path, out, bootstrap_samples=20, seed=0)
    assert (out / "paired_deltas.csv").exists()
    assert (out / "bootstrap_ci.csv").exists()
    assert (out / "statistical_report.md").exists()


def test_plotting_smoke_creates_expected_figures(tmp_path):
    _write_reporting_fixture(tmp_path)
    stats_out = tmp_path / "stats"
    analyze(tmp_path, tmp_path, stats_out, bootstrap_samples=20, seed=0)

    fig_out = tmp_path / "figures"
    plot(tmp_path, stats_out, fig_out)
    expected = [
        "support_auprc_by_method",
        "effect_spearman_by_method",
        "strong_effect_auprc_by_method",
        "regime_method_effect_heatmap",
        "fisher_vs_raw_delta_by_regime",
        "s6_true_edge_score_vs_oracle",
        "s6_oracle_rank_vs_method_rank",
        "support_vs_effect_tradeoff",
    ]
    for stem in expected:
        assert (fig_out / f"{stem}.pdf").exists()
        assert (fig_out / f"{stem}.png").exists()


def test_export_paper_tables_creates_expected_files(tmp_path):
    _write_reporting_fixture(tmp_path)
    stats_out = tmp_path / "stats"
    analyze(tmp_path, tmp_path, stats_out, bootstrap_samples=20, seed=0)
    dream4 = tmp_path / "dream4"
    dream4.mkdir()
    pd.DataFrame(
        [
            {
                "method": "ig_dynotears_fisher_score",
                "cases": 5,
                "auprc_mean": 0.08,
                "auroc_mean": 0.64,
                "best_f1_mean": 0.06,
                "shd_mean": 100.0,
                "runtime_sec_mean": 1.2,
            },
            {
                "method": "dynotears_raw_score",
                "cases": 5,
                "auprc_mean": 0.05,
                "auroc_mean": 0.63,
                "best_f1_mean": 0.09,
                "shd_mean": 120.0,
                "runtime_sec_mean": 1.0,
            },
        ]
    ).to_csv(dream4 / "method_summary.csv", index=False)

    out = tmp_path / "tables"
    export_tables(tmp_path, stats_out, tmp_path, stats_out, out, dream4_dir=dream4)
    expected = [
        "table_1_support_recovery",
        "table_2_effect_recovery",
        "table_3_paired_deltas",
        "table_4_regime_deltas",
        "table_5_family_aware_v0",
        "table_6_dream4_size100_graph_recovery",
    ]
    for stem in expected:
        assert (out / f"{stem}.md").exists()
        assert (out / f"{stem}.csv").exists()
        latex = out / f"{stem}.tex"
        assert latex.exists()
        text = latex.read_text(encoding="utf-8")
        assert "\\begin{tabular}" in text
        assert "\\toprule" in text
        assert "nan" not in text.lower()
    dream4_text = (out / "table_6_dream4_size100_graph_recovery.tex").read_text(
        encoding="utf-8"
    )
    assert "DREAM4 Size100 graph recovery" in dream4_text


def test_latex_experiment_artifact_references_tables_and_figures():
    tex = Path("docs/paper/ig_dynotears_experiment.tex")
    text = tex.read_text(encoding="utf-8")
    required_sections = [
        "Dynamic Causal Discovery with Causal Effect Ranking",
        "Problem Formulation and Methodology",
        "Main Results",
        "S6 Stress Test",
        "DREAM4 Size100 Robustness",
        "Limitations and Next Steps",
        "Family-Aware Follow-Up",
    ]
    for section in required_sections:
        assert section in text
    assert "\\theta^\\star_{i\\to j}" in text
    assert "Variant C, a distributional effect" in text
    assert "AUPRC and AUROC" in text
    assert "EffectWeightedAUPRC" in text
    assert "DREAM4 is not used to validate" in text
    assert "\\theta^\\star_{i\\to j}" in text

    expected_labels = [
        "tab:compact-main",
        "tab:primary-paired",
        "tab:family-aware",
        "tab:dream4-size100",
    ]
    for label in expected_labels:
        assert f"\\label{{{label}}}" in text

    expected_figures = [
        "effect_spearman_by_method.pdf",
        "fisher_vs_raw_delta_by_regime.pdf",
        "s6_oracle_rank_vs_method_rank.pdf",
    ]
    for figure in expected_figures:
        assert figure in text


def test_paper_handoff_and_notebook_use_effect_ranking_framing():
    handoff = Path("docs/paper/gpt55_pro_extended_handoff.md").read_text(encoding="utf-8")
    assert "Dynamic Causal Discovery with Causal Effect Ranking" in handoff
    assert "theta^*_{i -> j}" in handoff
    assert "EffectWeightedAUPRC" in handoff
    assert "PCMCI / PCMCI+" in handoff
    assert "results/dream4_size100_v1_model_comparison" in handoff

    nb = json.loads(
        Path("docs/paper/ig_dynotears_computational_experiment_walkthrough.ipynb").read_text(
            encoding="utf-8"
        )
    )
    notebook_text = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "Dynamic Causal Discovery with Causal Effect Ranking" in notebook_text
    assert "\\theta^*_{i\\to j}" in notebook_text
    assert "Variant C: distributional effect" in notebook_text
    assert "Future Benchmark Model Set" in notebook_text
