"""Unit tests verifying vectorized multi-target estimators match scalar reference."""

import numpy as np
from src.estimators import analyze_blocks, _design, _variance, _approx
from src.multi_estimators import (
    analyze_blocks_vec,
    analyze_saunshi_vec,
    design_matrix_and_eigs,
    sample_quartet_masks,
    sample_cube_masks,
    sample_saunshi_masks,
    bh_fdr,
)


def test_analyze_blocks_vec_matches_scalar():
    rng = np.random.default_rng(123)
    d, k = 128, 64
    C, eig, s = design_matrix_and_eigs(d, k, q=2)
    C_ref, eig_ref = _design(d, k, 2, s)
    assert np.allclose(C, C_ref)
    assert np.allclose(eig, eig_ref)

    M, V, R, T = 24, 4, 4, 5
    y = rng.normal(size=(M, V, R, T))
    # Target 0: pure deterministic additive (zero contrast, zero noise)
    y[:, :, :, 0] = np.array([1.0, 2.0, 3.0, 4.0])[None, :, None]
    # Make additive: 1 - 2 - 3 + 4 = 0
    y[:, 3, :, 0] = y[:, 1, :, 0] + y[:, 2, :, 0] - y[:, 0, :, 0]

    vec = analyze_blocks_vec(y, C, eig, ci="t")
    for t_idx in range(T):
        ref = analyze_blocks(y[:, :, :, t_idx], C_ref, eig_ref, np.random.default_rng(0), noise_test="gaussian", ci="t")
        assert np.isclose(vec["q_hat"][t_idx], ref["q_hat"], atol=1e-12)
        assert np.isclose(vec["r_star_hat"][t_idx], ref["r_star_hat"], atol=1e-12)
        assert np.isclose(vec["sigma2_hat"][t_idx], ref["sigma2_hat"], atol=1e-12)
        assert np.isclose(vec["var_f_hat"][t_idx], ref["var_f_hat"], atol=1e-12)
        assert np.isclose(vec["ci_lo"][t_idx], ref["ci_lo"], atol=1e-12)
        assert np.isclose(vec["ci_hi"][t_idx], ref["ci_hi"], atol=1e-12)
        assert np.isclose(vec["p_value"][t_idx], ref["p_value"], atol=1e-12)
        assert bool(vec["r2_add_screened"][t_idx]) == bool(ref["r2_add_screened"])
        if not ref["r2_add_screened"]:
            assert np.isclose(vec["r2_add_hat"][t_idx], ref["r2_add_hat"], atol=1e-12)
            assert np.isclose(vec["r2_ci_lo"][t_idx], ref["r2_ci_lo"], atol=1e-12)
            assert np.isclose(vec["r2_ci_hi"][t_idx], ref["r2_ci_hi"], atol=1e-12)


def test_saunshi_vec_matches_scalar_formula():
    rng = np.random.default_rng(7)
    d, k, M, T = 128, 64, 20, 4
    masks, distances, weights = sample_saunshi_masks(d, k, M, 0.25, rng)
    assert masks.shape == (M, 6, k)
    for m in range(M):
        for j, r in enumerate(distances):
            inter = len(set(masks[m, 2 * j]) & set(masks[m, 2 * j + 1]))
            assert k - inter == r

    y = rng.normal(size=(M, 6, 2, T))
    vec = analyze_saunshi_vec(y, weights)
    for t_idx in range(T):
        yt = y[:, :, :, t_idx]
        v, pseudo, sig = _variance(yt)
        a = yt.mean(2)
        a -= a.mean(0)
        cross = a[:, ::2] * a[:, 1::2]
        cp = (M * cross - cross.sum(0) / (M - 1)) / (M - 2)
        q = pseudo - cp @ weights
        ref = _approx(q)
        assert np.isclose(vec["r_star_hat"][t_idx], ref["r_star_hat"], atol=1e-12)
        assert np.isclose(vec["ci_lo"][t_idx], ref["ci_lo"], atol=1e-12)
        assert np.isclose(vec["ci_hi"][t_idx], ref["ci_hi"], atol=1e-12)
        assert np.isclose(vec["p_value"][t_idx], ref["p_value"], atol=1e-12)


def test_mask_samplers_exact_distances_and_annihilation():
    rng = np.random.default_rng(99)
    d, k, s = 128, 64, 22
    q_masks = sample_quartet_masks(d, k, s, 10, rng)
    assert q_masks.shape == (10, 4, k)
    b = rng.normal(size=d)
    for m in range(10):
        sets = [set(q_masks[m, v]) for v in range(4)]
        assert all(len(st) == k for st in sets)
        assert k - len(sets[0] & sets[1]) == s
        assert k - len(sets[0] & sets[2]) == s
        assert k - len(sets[0] & sets[3]) == 2 * s
        vals = [b[q_masks[m, v]].sum() for v in range(4)]
        assert abs(vals[0] - vals[1] - vals[2] + vals[3]) < 1e-12

    c_masks, sizes = sample_cube_masks(d, k, 4, 5, rng)
    assert c_masks.shape == (5, 16, k)
    assert sizes.sum() == k
    C4, _, _ = design_matrix_and_eigs(d, k, 4)
    assert C4.shape == (11, 16)
    for m in range(5):
        vals = np.array([b[c_masks[m, v]].sum() for v in range(16)])
        assert np.max(np.abs(C4 @ vals)) < 1e-12


def test_bh_fdr():
    p = np.array([0.001, 0.01, 0.04, 0.5, 0.9])
    q = bh_fdr(p)
    assert np.all(q >= p)
    assert np.all(q <= 1.0)
    assert np.isclose(q[0], 0.005)
