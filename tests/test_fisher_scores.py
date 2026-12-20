import numpy as np

from ig_dynotears.fisher import gaussian_edge_strength, gaussian_fisher_weights


def test_fisher_weights_shapes_and_nonnegative():
    X = np.random.default_rng(0).normal(size=(20, 3))
    Y = np.random.default_rng(1).normal(size=(20, 6))
    sigma2 = np.array([1.0, 2.0, 3.0])
    w, b = gaussian_fisher_weights(X, Y, sigma2)
    assert w.shape == (3, 3)
    assert b.shape == (6, 3)
    assert np.all(w >= 0)
    assert np.all(b >= 0)
    assert np.all(np.diag(w) == 0)


def test_fisher_edge_strength_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2))
    Y = rng.normal(size=(30, 4))
    W = np.array([[0.0, 0.2], [0.0, 0.0]])
    B = np.zeros((4, 2))
    B[0, 1] = 0.5
    sigma2 = np.ones(2)
    es0, es_lag, raw, fisher = gaussian_edge_strength(X, Y, W, B, sigma2, max_lag=2)
    assert es0.shape == (2, 2)
    assert es_lag.shape == (2, 2, 2)
    assert raw.shape == (2, 2)
    assert fisher.shape == (2, 2)
    assert es_lag[0, 0, 1] > 0
