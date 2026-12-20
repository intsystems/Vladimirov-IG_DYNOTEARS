import numpy as np

from ig_smap_cd.data.bci import bci2a_motor_channel_groups, covariance_states_from_epochs
from ig_smap_cd.evaluation.surrogates import circular_shift_by_segments
from ig_smap_cd.models.ig_dynotears import IGDYNOTEARS, IGDYNOTEARSConfig


def test_covariance_states_from_epochs_preserves_trial_segments():
    rng = np.random.default_rng(0)
    epochs = rng.normal(size=(3, 12, 5))
    groups = {"left": [0, 1], "right": [3, 4]}

    states, segments, times = covariance_states_from_epochs(
        epochs,
        groups=groups,
        window=4,
        step=4,
        shrinkage=0.05,
    )

    assert set(states) == {"left", "right"}
    assert states["left"].shape == (9, 2, 2)
    assert np.array_equal(times, np.array([3, 7, 11]))
    assert np.array_equal(segments, np.repeat(np.arange(3), 3))


def test_ig_dynotears_accepts_trial_segments_without_self_loops():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(8, 2, 2))
    states = {
        "a": np.stack([mat @ mat.T + np.eye(2) for mat in base]),
        "b": np.stack([mat @ mat.T + 2.0 * np.eye(2) for mat in base[::-1]]),
    }
    segments = np.repeat([0, 1], 4)
    model = IGDYNOTEARS(IGDYNOTEARSConfig(lags=(1,), max_iter=5)).fit(
        states,
        segments=segments,
    )
    edge_scores = model.score_edges()

    assert set(edge_scores["n_samples"]) == {8}
    assert np.all(np.diag(model.get_adjacency(weighted=False).values) == 0)


def test_bci2a_motor_groups_and_segment_shift():
    ch_names = [f"EEG-{i}" for i in range(22)]
    groups = bci2a_motor_channel_groups(ch_names)
    assert {"left_sensorimotor", "midline_sensorimotor", "right_sensorimotor"} <= set(groups)

    X = np.arange(12).reshape(6, 2)
    segments = np.repeat([0, 1, 2], 2)
    shifted = circular_shift_by_segments(X, segments, shift=1)
    assert np.array_equal(shifted[:2], X[4:6])
    assert np.array_equal(shifted[2:4], X[:2])
