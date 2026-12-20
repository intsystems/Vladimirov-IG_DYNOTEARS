from ig_smap_cd.data.synthetic import generate_synthetic_spd_dataset
from ig_smap_cd.states.covariance import sliding_covariance


def test_generate_synthetic_spd_dataset_shapes():
    dataset = generate_synthetic_spd_dataset(
        {
            "seed": 123,
            "n_nodes": 3,
            "n_steps": 50,
            "spd_dim": 3,
            "edges": [[0, 1, 1], [1, 2, 2]],
        }
    )
    assert len(dataset.states) == 3
    assert dataset.adjacency.shape == (3, 3)
    for state in dataset.states.values():
        assert state.shape == (50, 3, 3)


def test_sliding_covariance_is_causal_no_future_leakage():
    X = generate_synthetic_spd_dataset(
        {
            "seed": 5,
            "n_nodes": 2,
            "n_steps": 40,
            "spd_dim": 2,
        }
    ).latent
    window = 8
    covs, _ = sliding_covariance(X, window=window)

    changed_future = X.copy()
    changed_future[20:] += 100.0
    covs_changed, _ = sliding_covariance(changed_future, window=window)

    # The covariance whose right edge is t=19 cannot depend on samples t>=20.
    assert (window - 1) + 12 == 19
    assert (covs[:13] == covs_changed[:13]).all()
