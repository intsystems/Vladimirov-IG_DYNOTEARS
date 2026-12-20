import numpy as np

from ig_dynotears.preprocessing import build_lagged_matrices


def test_single_trajectory_windowing_order():
    X = np.arange(5 * 2, dtype=float).reshape(5, 2)
    X_cur, Y, C, meta = build_lagged_matrices(X, max_lag=2)
    assert C is None
    assert X_cur.shape == (3, 2)
    assert Y.shape == (3, 4)
    np.testing.assert_array_equal(X_cur[0], X[2])
    np.testing.assert_array_equal(Y[0], np.concatenate([X[1], X[0]]))
    assert meta["n_trajectories"] == 1


def test_multiple_trajectories_no_cross_leakage():
    X = np.stack([np.arange(5).reshape(5, 1), 100 + np.arange(5).reshape(5, 1)], axis=0)
    X_cur, Y, _, meta = build_lagged_matrices(X, max_lag=1)
    assert X_cur.shape == (8, 1)
    assert Y.shape == (8, 1)
    # First row of second trajectory uses 100, not the final value from trajectory 0.
    idx = list(meta["row_trajectory"]).index(1)
    assert X_cur[idx, 0] == 101
    assert Y[idx, 0] == 100
