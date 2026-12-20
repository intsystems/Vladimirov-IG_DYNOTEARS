import numpy as np
import pandas as pd

from ig_smap_cd.evaluation.timegraph import timegraph_metrics_table


def test_timegraph_summary_metrics_contract_and_no_self_loop_behavior():
    truth = pd.DataFrame(
        {
            "graph_id": ["g0", "g0"],
            "scenario": ["unit", "unit"],
            "variant_id": ["A1", "A1"],
            "source": ["x0", "x1"],
            "target": ["x1", "x0"],
            "lag": [1.0, np.nan],
            "is_edge_true": [True, False],
        }
    )
    predictions = pd.DataFrame(
        {
            "graph_id": ["g0", "g0", "g0", "g0"],
            "scenario": ["unit", "unit", "unit", "unit"],
            "variant_id": ["A1", "A1", "A1", "A1"],
            "method": ["ig_dynotears"] * 4,
            "source": ["x0", "x0", "x1", "x1"],
            "target": ["x1", "x1", "x0", "x0"],
            "lag": [1, 2, 1, 2],
            "score": [0.8, 0.2, 0.1, 0.05],
            "is_edge_pred": [True, False, False, False],
            "runtime_sec": [0.3, 0.3, 0.3, 0.3],
            "n_points": [100, 100, 100, 100],
            "n_vars": [2, 2, 2, 2],
            "max_lag": [2, 2, 2, 2],
            "noise_type": ["gaussian"] * 4,
            "missing_policy": ["none"] * 4,
            "irregular_policy": ["regular"] * 4,
            "confounded": [False] * 4,
        }
    )

    metrics = timegraph_metrics_table(predictions, truth, threshold=0.5)

    assert metrics.iloc[0]["summary_auprc"] == 1.0
    assert metrics.iloc[0]["summary_precision"] == 1.0
    assert metrics.iloc[0]["summary_recall"] == 1.0
    assert metrics.iloc[0]["summary_tpr"] == 1.0
    assert metrics.iloc[0]["summary_fdr"] == 0.0
    assert metrics.iloc[0]["summary_shd"] == 0.0
    assert metrics.iloc[0]["precision_at_true_edges"] == 1.0
    assert metrics.iloc[0]["lag_mae"] == 0.0
    assert np.isnan(metrics.iloc[0]["temporal_auprc"])
