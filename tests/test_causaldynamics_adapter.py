import numpy as np
import pandas as pd
import pytest

from ig_smap_cd.data.causaldynamics import (
    PREDICTION_COLUMNS,
    causal_spd_states_from_instance,
    edge_scores_to_prediction_table,
    generate_mock_tier2_instances,
    require_causaldynamics,
    true_edges_table,
)


def test_mock_causaldynamics_adapter_shapes():
    instance = generate_mock_tier2_instances(
        {
            "scenario": "unit",
            "seed": 7,
            "n_graphs": 1,
            "n_nodes": 3,
            "node_dim": 2,
            "n_timesteps": 48,
            "edge_probability": 0.5,
        }
    )[0]

    states, times = causal_spd_states_from_instance(instance, window=8, step=4)
    assert sorted(states) == ["node_0", "node_1", "node_2"]
    assert len(times) == 11
    for value in states.values():
        assert value.shape == (11, 2, 2)
        assert np.all(np.isfinite(value))
        assert np.allclose(value, np.swapaxes(value, -1, -2))

    truth = true_edges_table(instance)
    assert len(truth) == 6
    assert {"graph_id", "scenario", "source", "target", "lag", "is_edge_true"} <= set(
        truth.columns
    )


def test_causaldynamics_prediction_table_contract():
    edge_scores = pd.DataFrame(
        {
            "source": ["node_0", "node_1"],
            "target": ["node_1", "node_0"],
            "lag": [1, 2],
            "score": [0.12, -0.02],
        }
    )
    table = edge_scores_to_prediction_table(
        edge_scores,
        graph_id="graph_000",
        scenario="unit",
        method="ig_dynotears",
        threshold=0.02,
        runtime_sec=0.5,
    )

    assert list(table.columns) == PREDICTION_COLUMNS
    assert table["is_edge_pred"].tolist() == [True, False]
    assert table["runtime_sec"].tolist() == [0.5, 0.5]


def test_causaldynamics_package_error_is_clear_when_missing():
    try:
        require_causaldynamics()
    except ImportError as exc:
        assert "CausalDynamics is not installed" in str(exc)
    else:
        pytest.skip("CausalDynamics package is installed in this environment.")
