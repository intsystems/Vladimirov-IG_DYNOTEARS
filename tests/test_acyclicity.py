import numpy as np
import pytest

from ig_dynotears.acyclicity import acyclicity_constraint, acyclicity_gradient


def test_acyclicity_zero_for_dag():
    W = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.7], [0.0, 0.0, 0.0]])
    assert acyclicity_constraint(W) == pytest.approx(0.0, abs=1e-12)


def test_acyclicity_positive_for_cycle():
    W = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.7], [0.8, 0.0, 0.0]])
    assert acyclicity_constraint(W) > 0.0


def test_acyclicity_gradient_shape():
    W = np.array([[0.0, 0.5], [0.2, 0.0]])
    G = acyclicity_gradient(W)
    assert G.shape == W.shape
    assert np.all(np.isfinite(G))
