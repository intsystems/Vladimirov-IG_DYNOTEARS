import numpy as np

from ig_dynotears.baselines import (
    BASELINE_REGISTRY,
    conditional_var_granger_scores,
    dynotears_vanilla_scores,
    family_aware_l1_optimizer_scores,
    family_aware_nll_gain_scores,
    lagged_correlation_scores,
    _family_nll,
    _sigmoid,
    transfer_entropy_scores,
)
from ig_dynotears.datasets.synthetic import generate_mixed_family_dbn


def _toy_series():
    rng = np.random.default_rng(123)
    X = rng.normal(scale=0.2, size=(120, 3))
    for t in range(2, X.shape[0]):
        X[t, 1] += 0.9 * X[t - 1, 0]
        X[t, 2] += 0.7 * X[t - 2, 1]
    return X


def test_lagged_correlation_scores_shape_and_diagonal():
    result = lagged_correlation_scores(_toy_series(), max_lag=2)
    assert result.method == "lagged_correlation"
    assert result.scores.shape == (3, 3)
    assert np.all(result.scores >= 0)
    assert np.all(np.diag(result.scores) == 0)


def test_conditional_var_granger_scores_shape_and_signal():
    result = conditional_var_granger_scores(_toy_series(), max_lag=2)
    assert result.scores.shape == (3, 3)
    assert result.scores[0, 1] > 0
    assert np.all(np.diag(result.scores) == 0)


def test_dynotears_vanilla_scores_smoke():
    result = dynotears_vanilla_scores(_toy_series(), max_lag=2, max_iter=20, max_outer_iter=2)
    assert result.scores.shape == (3, 3)
    assert np.all(np.diag(result.scores) == 0)


def test_transfer_entropy_scores_smoke():
    result = transfer_entropy_scores(_toy_series(), max_lag=2, n_bins=4)
    assert result.scores.shape == (3, 3)
    assert np.all(np.diag(result.scores) == 0)


def test_family_aware_v0_registry_and_finite_scores():
    assert "ig_dynotears_family_aware_v0" in BASELINE_REGISTRY
    data = generate_mixed_family_dbn(
        regime="S2_mixed_family",
        n_points=120,
        n_vars=6,
        max_lag=2,
        seed=123,
    )
    result = family_aware_nll_gain_scores(
        data.X,
        variable_names=data.variable_names,
        max_lag=2,
        families=data.families,
        max_iter=30,
    )
    assert result.method == "ig_dynotears_family_aware_v0"
    assert result.scores.shape == (6, 6)
    assert np.isfinite(result.scores).all()
    assert np.all(np.diag(result.scores) == 0)


def test_family_aware_optimizer_v0_registry_and_finite_scores():
    assert "ig_dynotears_family_aware_optimizer_v0" in BASELINE_REGISTRY
    data = generate_mixed_family_dbn(
        regime="S6_anti_coefficient_effect",
        n_points=120,
        n_vars=6,
        max_lag=2,
        seed=321,
    )
    result = family_aware_l1_optimizer_scores(
        data.X,
        variable_names=data.variable_names,
        max_lag=2,
        families=data.families,
        lambda_l1=0.01,
        max_iter=30,
    )
    assert result.method == "ig_dynotears_family_aware_optimizer_v0"
    assert result.scores.shape == (6, 6)
    assert np.isfinite(result.scores).all()
    assert np.all(np.diag(result.scores) == 0)
    assert result.metadata["include_contemporaneous"] is False


def test_family_aware_nll_clips_bernoulli_and_poisson_values():
    eta = np.array([-1000.0, 0.0, 1000.0])
    p = _sigmoid(eta)
    assert np.all(p > 0.0)
    assert np.all(p < 1.0)
    bernoulli_nll = _family_nll(np.array([0.0, 1.0, 1.0]), eta, "bernoulli")
    poisson_nll = _family_nll(np.array([0.0, 2.0, 5.0]), eta, "poisson")
    gaussian_nll = _family_nll(np.array([0.0, 1.0, 2.0]), eta, "gaussian")
    assert np.isfinite(bernoulli_nll)
    assert np.isfinite(poisson_nll)
    assert np.isfinite(gaussian_nll)
