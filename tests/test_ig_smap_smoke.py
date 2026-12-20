import numpy as np

from ig_smap_cd.data.synthetic import generate_synthetic_spd_dataset
from ig_smap_cd.models.ig_dynotears import IGDYNOTEARS, IGDYNOTEARSConfig


def test_ig_dynotears_smoke_fit():
    dataset = generate_synthetic_spd_dataset(
        {
            "seed": 11,
            "n_nodes": 3,
            "n_steps": 120,
            "spd_dim": 3,
            "edges": [[0, 1, 1], [1, 2, 2]],
        }
    )
    model = IGDYNOTEARS(IGDYNOTEARSConfig(lags=(1, 2), max_iter=5)).fit(dataset.states)
    assert model.scores_ is not None
    assert model.scores_.shape == (3, 3)
    assert np.all(np.diag(model.scores_.values) == 0.0)
    assert len(model.pair_scores_frame()) == 6


def test_ig_dynotears_contract_outputs(tmp_path):
    dataset = generate_synthetic_spd_dataset(
        {
            "seed": 13,
            "n_nodes": 3,
            "n_steps": 110,
            "spd_dim": 3,
            "edges": [[0, 1, 1]],
        }
    )
    model = IGDYNOTEARS(IGDYNOTEARSConfig(lags=(1, 2), max_iter=5)).fit(dataset.states)

    edge_scores = model.score_edges()
    assert len(edge_scores) == 3 * 2 * 2
    assert {"source", "target", "lag", "score", "n_samples"} <= set(edge_scores)
    assert model.get_adjacency().shape == (3, 3)

    model.save_results(tmp_path)
    for name in [
        "edge_scores.csv",
        "best_edges.csv",
        "adjacency_scores.csv",
        "metrics.json",
        "config_resolved.yaml",
    ]:
        assert (tmp_path / name).exists()
