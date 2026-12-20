import numpy as np
import pytest

from ig_dynotears.metrics import (
    effect_ranking_metrics,
    evaluate_strong_effect_graph,
    evaluate_summary_graph,
    off_diagonal_spearman,
    precision_at_k,
    strong_effect_labels,
    structural_hamming_distance,
)


def test_metrics_known_small_graph():
    true = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    scores = np.array([[0, 0.9, 0.1], [0.2, 0, 0.8], [0.1, 0.3, 0]])
    m = evaluate_summary_graph(scores, true, thresholds=[0.5])
    assert m["auroc"] == 1.0
    assert m["auprc"] == 1.0
    assert m["shd"] == 0
    assert m["precision_at_true_edges"] == 1.0


def test_shd_off_diagonal():
    true = np.array([[0, 1], [0, 0]])
    pred = np.array([[1, 0], [0, 0]])
    assert structural_hamming_distance(pred, true) == 1


def test_precision_at_true_edges_ignores_self_loops():
    true = np.array([[0, 1], [0, 0]])
    scores = np.array([[99.0, 0.8], [0.1, 42.0]])
    assert precision_at_k(scores, true) == 1.0


def test_true_edge_effect_ranking_excludes_self_loops():
    true = np.array(
        [
            [1, 1, 0],
            [1, 1, 1],
            [0, 0, 1],
        ]
    )
    oracle = np.array(
        [
            [100.0, 0.9, 0.0],
            [0.2, 100.0, 0.5],
            [0.0, 0.0, 100.0],
        ]
    )
    good_scores = np.array(
        [
            [0.0, 0.8, 0.1],
            [0.1, 0.0, 0.4],
            [0.2, 0.3, 0.0],
        ]
    )
    bad_scores = np.array(
        [
            [0.0, 0.1, 0.2],
            [0.9, 0.0, 0.4],
            [0.3, 0.2, 0.0],
        ]
    )

    all_edge_corr = off_diagonal_spearman(good_scores, oracle)
    ranked = effect_ranking_metrics(good_scores, oracle, true, k=2)
    bad_ranked = effect_ranking_metrics(bad_scores, oracle, true, k=2)

    assert np.isfinite(all_edge_corr)
    assert ranked["oracle_spearman_true_edges"] == pytest.approx(1.0)
    assert ranked["ndcg_effect_at_true_edges"] > bad_ranked["ndcg_effect_at_true_edges"]
    assert ranked["effect_regret_at_true_edges"] == pytest.approx(0.0)


def test_strong_effect_graph_uses_top_oracle_true_edges_only():
    true = np.array(
        [
            [0, 1, 1],
            [0, 0, 1],
            [1, 0, 0],
        ]
    )
    oracle = np.array(
        [
            [0.0, 0.1, 0.9],
            [0.0, 0.0, 0.4],
            [0.2, 0.0, 0.0],
        ]
    )
    scores = np.array(
        [
            [99.0, 0.1, 0.8],
            [0.2, 99.0, 0.3],
            [0.2, 0.7, 99.0],
        ]
    )

    labels = strong_effect_labels(oracle, true, quantile=0.75)
    assert int(labels.sum()) == 1
    assert labels[0, 2] == 1
    assert np.all(np.diag(labels) == 0)

    metrics = evaluate_strong_effect_graph(scores, oracle, true, thresholds=[0.5])
    assert metrics["n_strong_effect_edges"] == 1
    assert metrics["strong_effect_auprc"] == pytest.approx(1.0)
