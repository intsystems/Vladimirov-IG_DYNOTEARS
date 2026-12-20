import numpy as np

from ig_smap_cd.geometry.spd import matrix_exp_sym, matrix_log_spd, sym_to_vec, vec_to_sym


def test_spd_log_exp_roundtrip():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4))
    C = A @ A.T + 0.5 * np.eye(4)
    C2 = matrix_exp_sym(matrix_log_spd(C))
    assert np.allclose(C, C2, atol=1e-8)


def test_sym_vec_roundtrip():
    rng = np.random.default_rng(1)
    S = rng.normal(size=(3, 3))
    S = 0.5 * (S + S.T)
    v = sym_to_vec(S)
    S2 = vec_to_sym(v, d=3)
    assert np.allclose(S, S2)
