import numpy as np

from ig_dynotears.datasets.synthetic import generate_mixed_family_dbn
from ig_dynotears.fisher import gaussian_edge_strength


def test_mixed_family_generator_shapes_and_values():
    data = generate_mixed_family_dbn(
        regime="S2_mixed_family",
        n_points=120,
        n_vars=6,
        max_lag=2,
        seed=7,
    )
    assert data.X.shape == (120, 6)
    assert data.true_summary_adj.shape == (6, 6)
    assert data.true_lagged_adj.shape == (2, 6, 6)
    assert data.coefficients.shape == (2, 6, 6)
    assert data.oracle_effect.shape == (2, 6, 6)
    assert np.isfinite(data.X).all()
    assert np.isfinite(data.oracle_effect).all()
    assert np.all(np.diag(data.true_summary_adj) == 0)

    for idx, family in enumerate(data.families):
        col = data.X[:, idx]
        if family == "bernoulli":
            assert set(np.unique(col)).issubset({0.0, 1.0})
        if family == "poisson":
            assert np.all(col >= 0)
            assert np.allclose(col, np.round(col))


def test_oracle_edge_effect_frame_has_all_candidate_lagged_edges():
    data = generate_mixed_family_dbn(n_points=80, n_vars=5, max_lag=3, seed=3)
    frame = data.oracle_edge_effects_frame()
    assert len(frame) == 3 * 5 * 4
    assert {
        "source",
        "target",
        "lag",
        "oracle_kl_effect",
        "is_edge",
        "target_family",
        "source_scale",
    } <= set(frame.columns)
    assert np.all(frame["source"] != frame["target"])


def test_gaussian_fisher_edge_strength_prefers_high_kl_scale():
    # Same coefficient and source signal, but smaller target variance has larger Fisher/KL effect.
    rng = np.random.default_rng(0)
    X_cur = rng.normal(size=(100, 2))
    Y_lag = rng.normal(size=(100, 2))
    W = np.zeros((2, 2))
    B = np.zeros((2, 2))
    B[1, 0] = 0.5
    B[0, 1] = 0.5
    _, _, _, fisher_scores = gaussian_edge_strength(
        X_cur,
        Y_lag,
        W,
        B,
        sigma2=np.array([0.25**2, 2.0**2]),
        max_lag=1,
    )
    assert fisher_scores[1, 0] > fisher_scores[0, 1]


def test_s6_anti_coefficient_effect_is_valid_and_disentangled():
    data = generate_mixed_family_dbn(
        regime="S6_anti_coefficient_effect",
        n_points=250,
        n_vars=8,
        max_lag=2,
        seed=3,
    )
    assert data.X.shape == (250, 8)
    assert np.isfinite(data.X).all()
    assert np.isfinite(data.oracle_effect).all()
    assert np.all(np.diag(data.true_summary_adj) == 0)
    assert data.source_scale is not None
    assert len(data.source_scale) == 8
    spearman = data.metadata["abscoef_oracle_spearman_summary"]
    inversion = data.metadata["rank_inversion_rate"]
    assert spearman <= 0.35 or inversion >= 0.45


def test_effect_guided_regimes_have_expected_cv_patterns():
    s3 = generate_mixed_family_dbn(
        regime="S3_distributional_effect_equalized",
        n_points=250,
        n_vars=8,
        max_lag=2,
        seed=5,
    )
    assert s3.metadata["coefficient_cv_true_edges"] > s3.metadata["oracle_effect_cv_true_edges"]

    s4 = generate_mixed_family_dbn(
        regime="S4_coefficient_equalized",
        n_points=250,
        n_vars=8,
        max_lag=2,
        seed=5,
    )
    assert s4.metadata["coefficient_cv_true_edges"] < s4.metadata["oracle_effect_cv_true_edges"]
