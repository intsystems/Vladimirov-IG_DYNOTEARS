import numpy as np
import pandas as pd

from ig_smap_cd.data.timegraph import (
    TimeGraphDataset,
    causal_lag_covariance_states,
    generate_mock_timegraph_instances,
    timegraph_prediction_table,
    timegraph_true_edges_table,
)


def test_timegraph_mock_adapter_and_state_shapes():
    dataset = generate_mock_timegraph_instances(
        {
            "variant_id": "A1",
            "scenario": "unit",
            "seed": 11,
            "n_graphs": 1,
            "n_vars": 3,
            "n_points": 40,
            "max_lag": 2,
            "edge_probability": 0.7,
        }
    )[0]

    states, times = causal_lag_covariance_states(
        dataset,
        embedding_dim=3,
        embedding_delay=1,
        window=6,
        step=3,
        missing_policy="none",
    )

    assert sorted(states) == ["x0", "x1", "x2"]
    assert len(times) == 11
    for value in states.values():
        assert value.shape == (11, 3, 3)
        assert np.all(np.isfinite(value))
        assert np.allclose(value, np.swapaxes(value, -1, -2))

    truth = timegraph_true_edges_table(dataset)
    assert len(truth) == 6
    assert set(["graph_id", "scenario", "variant_id", "source", "target"]) <= set(
        truth.columns
    )


def test_timegraph_causal_delay_covariance_has_no_future_leakage():
    X = np.column_stack(
        [
            np.linspace(0.0, 1.0, 50),
            np.sin(np.linspace(0.0, 3.0, 50)),
        ]
    )
    graph = np.array([[0.0, 1.0], [0.0, 0.0]])
    dataset = TimeGraphDataset(
        graph_id="g0",
        variant_id="A1",
        scenario="unit",
        X=X,
        variable_names=["x0", "x1"],
        summary_graph=graph,
        max_lag=1,
    )
    states, times = causal_lag_covariance_states(
        dataset,
        embedding_dim=3,
        embedding_delay=1,
        window=8,
        step=2,
    )
    changed = X.copy()
    cutoff = int(times[2])
    changed[cutoff + 1 :] += 100.0
    changed_dataset = TimeGraphDataset(
        graph_id="g0",
        variant_id="A1",
        scenario="unit",
        X=changed,
        variable_names=["x0", "x1"],
        summary_graph=graph,
        max_lag=1,
    )
    changed_states, _ = causal_lag_covariance_states(
        changed_dataset,
        embedding_dim=3,
        embedding_delay=1,
        window=8,
        step=2,
    )

    for name in states:
        assert np.allclose(states[name][:3], changed_states[name][:3])


def test_timegraph_prediction_table_columns():
    dataset = generate_mock_timegraph_instances(
        {"variant_id": "A1", "n_graphs": 1, "n_vars": 2, "n_points": 30, "seed": 12}
    )[0]
    edge_scores = np.array([[0.0, 0.7], [0.1, 0.0]])
    rows = []
    for source_idx, source in enumerate(dataset.variable_names):
        for target_idx, target in enumerate(dataset.variable_names):
            if source == target:
                continue
            rows.append(
                {
                    "source": source,
                    "target": target,
                    "lag": 1,
                    "score": edge_scores[source_idx, target_idx],
                }
            )
    table = timegraph_prediction_table(
        edge_scores=pd.DataFrame(rows),
        dataset=dataset,
        method="ig_dynotears",
        threshold=0.2,
        runtime_sec=0.1,
    )
    assert "variant_id" in table.columns
    assert table["is_edge_pred"].tolist() == [True, False]
