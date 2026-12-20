from ig_smap_cd.data.synthetic import generate_synthetic_spd_dataset
from ig_smap_cd.models.baselines import (
    BaselineResult,
    dynotears_scores,
    pcmci_scores,
    pyinform_transfer_entropy_scores,
    statsmodels_granger_scores,
    transfer_entropy_scores,
    var_granger_scores,
)
from ig_smap_cd.models.ig_dynotears import IGDYNOTEARS, IGDYNOTEARSConfig


def test_synthetic_baselines_smoke():
    dataset = generate_synthetic_spd_dataset(
        {
            "seed": 41,
            "n_nodes": 3,
            "n_steps": 70,
            "spd_dim": 2,
            "edges": [[0, 1, 1]],
        }
    )
    cfg = IGDYNOTEARSConfig(lags=(1,), max_iter=5)

    var_result = var_granger_scores(
        dataset.latent,
        lags=(1,),
        history=0,
        n_splits=2,
        node_names=dataset.node_names,
    )
    ig_model = IGDYNOTEARS(cfg).fit(dataset.states)
    ig_result = BaselineResult(
        method="ig_dynotears",
        adjacency_scores=ig_model.get_adjacency(weighted=True),
        edge_scores=ig_model.score_edges(),
        best_edges=ig_model.pair_scores_frame(),
    )
    te_result = transfer_entropy_scores(dataset.latent, lags=(1,), node_names=dataset.node_names)
    pyinform_te_result = pyinform_transfer_entropy_scores(
        dataset.latent,
        lags=(1,),
        node_names=dataset.node_names,
    )
    statsmodels_result = statsmodels_granger_scores(
        dataset.latent,
        lags=(1,),
        node_names=dataset.node_names,
    )
    pcmci_result = pcmci_scores(dataset.latent, lags=(1,), node_names=dataset.node_names)
    dynotears_result = dynotears_scores(
        dataset.latent,
        lags=(1,),
        max_iter=5,
        node_names=dataset.node_names,
    )

    results = [
        var_result,
        ig_result,
        te_result,
        pyinform_te_result,
        statsmodels_result,
        pcmci_result,
        dynotears_result,
    ]
    for result in results:
        assert result.adjacency_scores.shape == (3, 3)
        assert len(result.best_edges) == 6
        assert len(result.edge_scores) == 6
