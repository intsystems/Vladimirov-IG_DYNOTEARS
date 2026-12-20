from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ig_dynotears.baselines import (
    BASELINE_REGISTRY,
    dynotears_vanilla_no_standardize,
    ig_dynotears_two_stage_fisher,
)
from ig_dynotears.experiments.analyze_mixed_family import (
    _rank_inversion_rate,
    analyze,
    family_method_summary,
    effect_recovery_from_edges,
    effect_recovery_summary,
    load_mixed_family_results,
    method_delta_summary,
    oracle_vs_score_summary,
    score_identity_summary,
    top_false_tables,
)


def _toy_series() -> np.ndarray:
    rng = np.random.default_rng(123)
    X = rng.normal(scale=0.2, size=(80, 3))
    for t in range(2, X.shape[0]):
        X[t, 1] += 0.8 * X[t - 1, 0]
    return X


def _write_diagnostic_fixture(root):
    metrics = pd.DataFrame(
        [
            {
                "case": "c0",
                "regime": "S1",
                "method": "ig_dynotears_fisher_score",
                "auprc": 0.8,
                "auroc": 0.9,
                "best_f1": 0.7,
                "precision_at_true_edges": 1.0,
                "shd": 1,
                "oracle_spearman": 0.6,
                "runtime_sec": 0.1,
            },
            {
                "case": "c0",
                "regime": "S1",
                "method": "dynotears_raw_score",
                "auprc": 0.7,
                "auroc": 0.85,
                "best_f1": 0.6,
                "precision_at_true_edges": 0.5,
                "shd": 2,
                "oracle_spearman": 0.4,
                "runtime_sec": 0.1,
            },
            {
                "case": "c0",
                "regime": "S1",
                "method": "dynotears_vanilla",
                "auprc": 0.7,
                "auroc": 0.85,
                "best_f1": 0.6,
                "precision_at_true_edges": 0.5,
                "shd": 2,
                "oracle_spearman": 0.4,
                "runtime_sec": 0.1,
            },
        ]
    )
    edges = pd.DataFrame(
        [
            {
                "case": "c0",
                "regime": "S1",
                "method": "ig_dynotears_fisher_score",
                "source": "X0",
                "target": "X1",
                "score": 0.9,
                "oracle_kl_effect": 0.8,
                "is_edge": 1,
                "target_family": "gaussian",
            },
            {
                "case": "c0",
                "regime": "S1",
                "method": "ig_dynotears_fisher_score",
                "source": "X2",
                "target": "X1",
                "score": 0.7,
                "oracle_kl_effect": 0.0,
                "is_edge": 0,
                "target_family": "gaussian",
            },
            {
                "case": "c0",
                "regime": "S1",
                "method": "dynotears_raw_score",
                "source": "X0",
                "target": "X1",
                "score": 0.5,
                "oracle_kl_effect": 0.8,
                "is_edge": 1,
                "target_family": "gaussian",
            },
            {
                "case": "c0",
                "regime": "S1",
                "method": "dynotears_raw_score",
                "source": "X2",
                "target": "X1",
                "score": 0.8,
                "oracle_kl_effect": 0.0,
                "is_edge": 0,
                "target_family": "gaussian",
            },
            {
                "case": "c0",
                "regime": "S1",
                "method": "dynotears_vanilla",
                "source": "X0",
                "target": "X1",
                "score": 0.5,
                "oracle_kl_effect": 0.8,
                "is_edge": 1,
                "target_family": "gaussian",
            },
            {
                "case": "c0",
                "regime": "S1",
                "method": "dynotears_vanilla",
                "source": "X2",
                "target": "X1",
                "score": 0.8,
                "oracle_kl_effect": 0.0,
                "is_edge": 0,
                "target_family": "gaussian",
            },
        ]
    )
    oracle = pd.DataFrame(
        [
            {
                "case": "c0",
                "regime": "S1",
                "source": "X0",
                "target": "X1",
                "lag": 1,
                "oracle_kl_effect": 0.8,
                "coefficient": 0.2,
                "is_edge": 1,
                "target_family": "gaussian",
            },
            {
                "case": "c0",
                "regime": "S1",
                "source": "X1",
                "target": "X2",
                "lag": 1,
                "oracle_kl_effect": 0.3,
                "coefficient": 0.9,
                "is_edge": 1,
                "target_family": "gaussian",
            },
            {
                "case": "c0",
                "regime": "S1",
                "source": "X2",
                "target": "X1",
                "lag": 1,
                "oracle_kl_effect": 0.0,
                "coefficient": 0.0,
                "is_edge": 0,
                "target_family": "gaussian",
            },
        ]
    )
    score_oracle = metrics[["case", "regime", "method", "oracle_spearman", "auprc", "auroc"]]
    metrics.to_csv(root / "aggregate_metrics.csv", index=False)
    edges.to_csv(root / "edge_scores.csv", index=False)
    oracle.to_csv(root / "oracle_edge_effects.csv", index=False)
    score_oracle.to_csv(root / "score_vs_oracle_kl.csv", index=False)


def test_diagnostic_loader_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing required mixed-family result files"):
        load_mixed_family_results(tmp_path)


def test_diagnostic_tables_and_report(tmp_path):
    _write_diagnostic_fixture(tmp_path)
    data = load_mixed_family_results(tmp_path)

    delta = method_delta_summary(data["metrics"])
    assert "fisher_minus_raw_auprc" in delta.columns
    assert float(delta["fisher_minus_raw_auprc"].iloc[0]) == pytest.approx(0.1)

    family = family_method_summary(data["edges"])
    assert "target_family" in family.columns
    assert set(family["target_family"]) == {"gaussian"}

    oracle = oracle_vs_score_summary(data["edges"], data["oracle"])
    assert "abs_coefficient_oracle" in set(oracle["method"])
    assert {"rank_inversion_rate", "abscoef_oracle_spearman_lagged"} <= set(oracle.columns)

    effect_cases = effect_recovery_from_edges(data["edges"])
    assert "oracle_spearman_true_edges" in effect_cases.columns
    effect_summary = effect_recovery_summary(effect_cases)
    assert "strong_effect_auprc_mean" in effect_summary.columns

    identity = score_identity_summary(data["edges"])
    assert "effectively_identical" in identity.columns
    assert {"dynotears_vanilla", "dynotears_raw_score"} <= set(
        identity[["method_left", "method_right"]].to_numpy().ravel()
    )

    fps, fns = top_false_tables(data["edges"], top_n=2)
    assert (fps["is_edge"] == 0).all()
    assert (fns["is_edge"] == 1).all()
    assert (fps["source"] != fps["target"]).all()
    assert (fns["source"] != fns["target"]).all()

    out = tmp_path / "out"
    analyze(tmp_path, out, top_n=2)
    report = (out / "diagnostics_report.md")
    assert report.exists()
    assert "Novelty readiness by regime" in report.read_text(encoding="utf-8")
    assert (out / "method_delta_summary.csv").exists()
    assert (out / "effect_recovery_summary.csv").exists()
    assert (out / "score_identity_summary.csv").exists()


def test_rank_inversion_rate_distinguishes_aligned_and_reversed_rankings():
    oracle = np.array([0.1, 0.3, 0.7])
    aligned = np.array([1.0, 2.0, 3.0])
    reversed_score = np.array([3.0, 2.0, 1.0])
    assert _rank_inversion_rate(aligned, oracle) == 0.0
    assert _rank_inversion_rate(reversed_score, oracle) == 1.0


def test_score_identity_summary_empty_pairs_keeps_schema(tmp_path):
    edges = pd.DataFrame(
        [
            {
                "case": "c0",
                "regime": "S6",
                "method": "ig_dynotears_family_aware_optimizer_v0",
                "source": "X0",
                "target": "X1",
                "score": 0.3,
                "is_edge": 1,
            },
            {
                "case": "c0",
                "regime": "S6",
                "method": "ig_dynotears_family_aware_v0",
                "source": "X0",
                "target": "X1",
                "score": 0.2,
                "is_edge": 1,
            },
        ]
    )
    summary = score_identity_summary(edges)
    assert summary.empty
    assert {"regime", "method_left", "method_right", "effectively_identical"} <= set(
        summary.columns
    )


def test_standardization_and_two_stage_aliases_smoke():
    required = {
        "ig_dynotears_raw_score",
        "ig_dynotears_fisher_score_original_scale",
        "ig_dynotears_fisher_score_no_standardize",
        "dynotears_vanilla_no_standardize",
        "dynotears_raw_score_no_standardize",
        "ig_dynotears_fisher_penalty_off_no_standardize",
        "ig_dynotears_two_stage_fisher",
    }
    assert required <= set(BASELINE_REGISTRY)

    vanilla = dynotears_vanilla_no_standardize(
        _toy_series(), max_lag=1, max_iter=10, max_outer_iter=1
    )
    assert vanilla.method == "dynotears_vanilla_no_standardize"
    assert np.isfinite(vanilla.scores).all()
    assert np.all(np.diag(vanilla.scores) == 0)

    two_stage = ig_dynotears_two_stage_fisher(
        _toy_series(), max_lag=1, max_iter=10, max_outer_iter=1
    )
    assert two_stage.method == "ig_dynotears_two_stage_fisher"
    assert np.isfinite(two_stage.scores).all()
    assert np.all(np.diag(two_stage.scores) == 0)

    original_scale = BASELINE_REGISTRY["ig_dynotears_fisher_score_original_scale"](
        _toy_series(), max_lag=1, max_iter=10, max_outer_iter=1
    )
    assert original_scale.method == "ig_dynotears_fisher_score_original_scale"
    assert np.isfinite(original_scale.scores).all()
    assert np.all(np.diag(original_scale.scores) == 0)
