import numpy as np
import pandas as pd

from ig_smap_cd.evaluation.graph_metrics import (
    graph_recovery_metrics,
    metrics_table_from_predictions,
    precision_at_k,
    structural_hamming_distance,
)


def test_graph_recovery_metrics_exclude_self_loops_and_compute_core_values():
    truth = np.array(
        [
            [1, 1, 0],
            [0, 1, 1],
            [0, 0, 1],
        ],
        dtype=float,
    )
    scores = np.array(
        [
            [99.0, 0.9, 0.8],
            [0.1, 99.0, 0.7],
            [0.2, 0.3, 99.0],
        ]
    )
    true_lags = np.array(
        [
            [np.nan, 1.0, np.nan],
            [np.nan, np.nan, 2.0],
            [np.nan, np.nan, np.nan],
        ]
    )
    pred_lags = np.array(
        [
            [np.nan, 1.0, 1.0],
            [1.0, np.nan, 1.0],
            [1.0, 1.0, np.nan],
        ]
    )

    metrics = graph_recovery_metrics(
        truth,
        scores,
        threshold=0.75,
        true_lags=true_lags,
        predicted_lags=pred_lags,
    )

    assert round(metrics["auprc"], 6) == round(5.0 / 6.0, 6)
    assert metrics["auroc"] == 0.875
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert round(metrics["f1"], 6) == round(0.5, 6)
    assert metrics["shd"] == 2.0
    assert metrics["precision_at_true_edges"] == 0.5
    assert metrics["lag_mae"] == 0.5
    assert structural_hamming_distance(truth, scores > 0.75) == 2


def test_precision_at_k_and_metrics_table_from_prediction_format():
    assert precision_at_k(np.array([1, 0, 1]), np.array([0.9, 0.8, 0.7]), 2) == 0.5

    truth = pd.DataFrame(
        {
            "graph_id": ["g0", "g0"],
            "scenario": ["unit", "unit"],
            "source": ["a", "b"],
            "target": ["b", "a"],
            "lag": [1.0, np.nan],
            "is_edge_true": [True, False],
        }
    )
    pred = pd.DataFrame(
        {
            "graph_id": ["g0", "g0", "g0", "g0"],
            "scenario": ["unit", "unit", "unit", "unit"],
            "method": ["ig_dynotears"] * 4,
            "source": ["a", "a", "b", "b"],
            "target": ["b", "b", "a", "a"],
            "lag": [1, 2, 1, 2],
            "score": [0.6, 0.2, 0.1, 0.05],
            "is_edge_pred": [True, False, False, False],
            "runtime_sec": [0.1, 0.1, 0.1, 0.1],
        }
    )

    table = metrics_table_from_predictions(pred, truth, threshold=0.5)
    assert list(table.columns) == [
        "scenario",
        "method",
        "graph_id",
        "auprc",
        "auroc",
        "f1",
        "precision",
        "recall",
        "shd",
        "precision_at_true_edges",
        "lag_mae",
        "runtime_sec",
    ]
    assert table.iloc[0]["f1"] == 1.0
    assert table.iloc[0]["lag_mae"] == 0.0
