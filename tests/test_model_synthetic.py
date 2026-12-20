import numpy as np

from ig_dynotears.datasets.synthetic import generate_synthetic_var
from ig_dynotears.model import IGDynoTears


def test_model_synthetic_fit_shapes():
    data = generate_synthetic_var(n_points=120, n_vars=4, max_lag=2, seed=3)
    model = IGDynoTears(max_lag=2, lambda_l1=0.01, max_iter=40).fit(
        data.X, variable_names=data.variable_names
    )
    result = model.to_result()
    assert result.W.shape == (4, 4)
    assert result.A.shape == (2, 4, 4)
    assert result.summary_fisher_score.shape == (4, 4)
    assert np.all(np.diag(result.summary_fisher_score) == 0)
    assert result.edge_strength_lagged.shape == (2, 4, 4)


def test_true_edge_receives_signal():
    # Deterministic simple system to make the recovery smoke stable.
    rng = np.random.default_rng(10)
    T = 180
    X = rng.normal(scale=0.2, size=(T, 3))
    for t in range(2, T):
        X[t, 1] += 0.9 * X[t - 1, 0]
        X[t, 2] += 0.7 * X[t - 2, 1]
    model = IGDynoTears(max_lag=2, lambda_l1=0.001, max_iter=60).fit(X)
    scores = model.summary_scores(use_fisher=True)
    assert scores[0, 1] > np.median(scores[~np.eye(3, dtype=bool)])
