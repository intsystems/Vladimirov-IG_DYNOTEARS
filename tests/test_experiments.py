import numpy as np

from ig_smap_cd.data.synthetic import generate_synthetic_spd_dataset
from ig_smap_cd.evaluation.metrics import graph_metrics, lag_mae, structural_hamming_distance
from ig_smap_cd.evaluation.surrogates import circular_shift_edge_pvalues
from ig_smap_cd.experiments.synthetic import iter_parameter_grid, run_synthetic_sweep
from ig_smap_cd.models.ig_dynotears import IGDYNOTEARS, IGDYNOTEARSConfig


def test_graph_metrics_include_shd_and_lag_mae():
    truth = np.array([[0, 1], [0, 0]])
    scores = np.array([[0.0, 0.7], [0.2, 0.0]])
    true_lags = np.array([[np.nan, 2.0], [np.nan, np.nan]])
    pred_lags = np.array([[np.nan, 1.0], [1.0, np.nan]])

    metrics = graph_metrics(
        truth,
        scores,
        threshold=0.5,
        true_lags=true_lags,
        predicted_lags=pred_lags,
    )

    assert metrics["shd"] == 0.0
    assert metrics["lag_mae"] == 1.0
    assert structural_hamming_distance(truth, scores > 0.5) == 0
    assert lag_mae(true_lags, pred_lags, true_adjacency=truth) == 1.0


def test_circular_shift_edge_pvalues_smoke():
    dataset = generate_synthetic_spd_dataset(
        {
            "seed": 21,
            "n_nodes": 2,
            "n_steps": 70,
            "spd_dim": 2,
            "edges": [[0, 1, 1]],
        }
    )
    cfg = IGDYNOTEARSConfig(lags=(1,), max_iter=5)
    model = IGDYNOTEARS(cfg).fit(dataset.states)
    pvalues, null_scores = circular_shift_edge_pvalues(
        dataset.states,
        observed_scores=model.get_adjacency(weighted=True),
        config=cfg,
        n=1,
        seed=4,
    )

    assert pvalues.shape == (2, 2)
    assert np.isnan(np.diag(pvalues.values)).all()
    assert len(null_scores) == 2


def test_synthetic_sweep_writes_contract_outputs(tmp_path):
    grid = iter_parameter_grid({"coupling_strength": [0.8, 1.0]})
    assert len(grid) == 2

    summary = run_synthetic_sweep(
        base_data_config={
            "seed": 31,
            "n_nodes": 2,
            "n_steps": 60,
            "spd_dim": 2,
            "edges": [[0, 1, 1]],
            "latent_noise": 0.03,
        },
        model_config=IGDYNOTEARSConfig(lags=(1,), max_iter=5),
        parameter_grid={"coupling_strength": [0.8]},
        output_dir=tmp_path,
        repeats=1,
        seed=31,
    )

    assert len(summary) == 1
    assert (tmp_path / "sweep_metrics.csv").exists()
    run_dir = tmp_path / str(summary.iloc[0]["run_name"])
    for name in ["edge_scores.csv", "best_edges.csv", "adjacency_scores.csv", "metrics.json"]:
        assert (run_dir / name).exists()
