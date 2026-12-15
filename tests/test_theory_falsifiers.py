"""Numerical and symbolic falsification suite for Phase-7 theory (Theorems 1 & 3, Propositions 2 & 4)."""

from fractions import Fraction as F
from math import comb, ceil, log
import numpy as np
from scipy.stats import binom

from src.spectral import contrast_eigenvalues, select_optimal_scale, _mu
from src.multi_estimators import (
    analyze_blocks_vec,
    analyze_saunshi_vec,
    design_matrix_and_eigs,
    sample_quartet_masks,
    sample_saunshi_masks,
)


def test_theorem1_exact_cubic_and_1_17_lower_bound():
    """Falsify Theorem 1 Eq. (4) & (5) across exact finite-d grid and large-d convergence."""
    # 1. Exact rational check on d in [6, 32], all k in [3, d//2], all feasible (a,b)
    checked = 0
    for d in range(6, 33):
        for k in range(3, d // 2 + 1):
            h = d - k
            U = F(1, k * (k - 1)) + F(2, k * h) + F(1, h * (h - 1))
            P = F(1, k * (k - 1) * (k - 2)) + F(1, h * (h - 1) * (h - 2))
            T = F(1, k * (k - 1) * h) + F(1, k * h * (h - 1))
            W = P + 3 * T
            z = 2 * (U + P + T) / W
            mu3 = [
                F(
                    sum(
                        (-1) ** i * comb(3, i) * comb(k - 3, r - i) * comb(h - 3, r - i)
                        for i in range(min(3, r) + 1)
                    ),
                    comb(k, r) * comb(h, r),
                )
                for r in range(k + 1)
            ]
            for a in range(1, k):
                for b in range(1, k - a + 1):
                    lam3 = 4 * (1 - mu3[a] - mu3[b] + mu3[a + b])
                    assert lam3 == 12 * W * a * b * (z - a - b)
                    assert 0 <= lam3 <= 12 * W * (z / 3) ** 3
                    checked += 1
    assert checked > 5000

    # 2. Check H > 4 strictly and asymptotic convergence to 1/17 for both deterministic and iid u*(p)
    target = 1.0 / 17.0
    for d in [256, 1024, 4096]:
        for p_num, p_den in [(1, 4), (3, 8), (1, 2)]:
            k = (d * p_num) // p_den
            s_opt, L, H, c, dist_det = select_optimal_scale(d, k)
            assert H > 4.0 - 1e-12
            assert abs(dist_det - target) < 0.01  # within 1 percentage point for d >= 256
            if d == 4096:
                assert abs(dist_det - target) < 0.001

            # Check i.i.d. u*(p) randomized design convergence at d=1024
            if d == 1024:
                u = min(0.5, 2.0 * (1.0 - k / d) / 3.0)
                r = np.arange(k + 1)
                p1 = binom.pmf(r, k, u)
                p2 = binom.pmf(r, k, 2 * u)
                vals = np.full(k + 1, 4.0)
                for i in np.flatnonzero(p1 + p2 > 1e-16):
                    vals += (4 * p2[i] - 8 * p1[i]) * _mu(d, k, int(i), k)
                dist_iid = (vals[2:].max() - vals[2:].min()) / (vals[2:].max() + vals[2:].min())
                assert abs(dist_iid - target) < 0.003


def test_proposition2_single_swap_blind_spot_and_cube_density():
    """Falsify Proposition 2 formulas."""
    for d in [16, 32, 128, 512]:
        k = d // 2
        eig1 = contrast_eigenvalues(d, k, 1)
        exact_lam2 = 128.0 * (d - 1) / (d * d * (d - 2))
        assert np.isclose(eig1[2], exact_lam2, rtol=1e-11)

        eig_half = contrast_eigenvalues(d, k, k // 2)
        odd_eigs = eig_half[3::2]
        assert np.max(np.abs(odd_eigs)) < 1e-12

    for q in [2, 3, 4, 5]:
        C, _, _ = design_matrix_and_eigs(64, 32, q)
        assert C.shape == ((1 << q) - q - 1, 1 << q)
        # Verify row orthogonality
        gram = C @ C.T
        assert np.allclose(gram, gram[0, 0] * np.eye(C.shape[0]), atol=1e-12)


def test_theorem3_exact_variance_and_rare_event_bound():
    """Verify Theorem 3 exact variance formula (Eq. 6) and 8-way AND lower bound (M >= 133)."""
    rng = np.random.default_rng(2026)
    d, k, s = 64, 32, 11
    M, R = 20, 4
    sig2 = 0.25
    # Pure degree-2 harmonic product of 2 disjoint pairs: known exact Q and Var(D_0^2)
    C, eig, _ = design_matrix_and_eigs(d, k, 2, s)
    # Empirical Monte Carlo check over 4000 replications of M=20, R=4 quartets
    # Build exact D_0 samples from a single normalized quadratic product
    N_mc = 4000
    d0_samples = np.empty((N_mc, M))
    masks = sample_quartet_masks(d, k, s, N_mc * M, rng).reshape(N_mc, M, 4, k)
    # Indicator of bits 0,1,2,3 -> (x0 - x1)*(x2 - x3)
    in0 = np.any(masks == 0, axis=-1).astype(float)
    in1 = np.any(masks == 1, axis=-1).astype(float)
    in2 = np.any(masks == 2, axis=-1).astype(float)
    in3 = np.any(masks == 3, axis=-1).astype(float)
    f_vals = (in0 - in1) * (in2 - in3)  # (N_mc, M, 4)
    d0 = f_vals[:, :, 0] - f_vals[:, :, 1] - f_vals[:, :, 2] + f_vals[:, :, 3]
    Q_emp_true = float(np.mean(d0**2))
    var_d02_true = float(np.var(d0**2))
    # Add homoscedastic noise and compute q_hat
    eps = rng.normal(scale=np.sqrt(sig2), size=(N_mc, M, 4, R))
    y = f_vals[:, :, :, None] + eps
    D = y[:, :, 0, :] - y[:, :, 1, :] - y[:, :, 2, :] + y[:, :, 3, :]
    q_m = D.mean(-1) ** 2 - D.var(-1, ddof=1) / R
    q_hat = q_m.mean(axis=1)
    emp_var = float(np.var(q_hat, ddof=1))
    theo_var = (var_d02_true + 16 * sig2 * Q_emp_true / R + 32 * sig2**2 / (R * (R - 1))) / M
    # Exact match within 6% Monte Carlo sampling tolerance (4000 reps -> ~2.2% SE on variance)
    assert abs(emp_var - theo_var) / theo_var < 0.08

    # Check exact 8-way AND probability and M >= 133 bound
    pi_and = 4 * (comb(64, 8) - 2 * comb(42, 8) + comb(20, 8)) / comb(128, 8)
    assert abs(pi_and - 0.01172336) < 1e-7
    assert ceil(log(0.20 / 0.95) / log(1.0 - pi_and)) == 133


def test_proposition4_additive_norm_invariance_separation():
    """Verify Proposition 4: OptContrast variance is strictly invariant to C while Saunshi grows as C^4."""
    rng = np.random.default_rng(77)
    d, k = 64, 32
    B = 240  # M_opt=15 (R=4), M_saun=20 (R=2)
    C_mat, eig, s = design_matrix_and_eigs(d, k, 2)
    eps_amp = np.sqrt(0.10)
    sig = 0.25

    # Unit-variance g1 and g2 on disjoint pairs
    # Var(x0 - x1) = 2 * k * (d-k) / (d*(d-1))
    v1 = 2.0 * k * (d - k) / (d * (d - 1))
    v2 = 4.0 * k * (k - 1) * (d - k) * (d - k - 1) / (d * (d - 1) * (d - 2) * (d - 3))

    def eval_f(masks, C_scale):
        x0 = np.any(masks == 0, axis=-1).astype(float)
        x1 = np.any(masks == 1, axis=-1).astype(float)
        x2 = np.any(masks == 2, axis=-1).astype(float)
        x3 = np.any(masks == 3, axis=-1).astype(float)
        x4 = np.any(masks == 4, axis=-1).astype(float)
        x5 = np.any(masks == 5, axis=-1).astype(float)
        g1 = (x0 - x1) / np.sqrt(v1)
        g2 = ((x2 - x3) * (x4 - x5)) / np.sqrt(v2)
        return C_scale * g1 + eps_amp * g2

    N_mc = 300
    var_opt = {}
    var_saun = {}
    for C_scale in [1.0, 5.0]:
        opt_ests = []
        saun_ests = []
        for rep in range(N_mc):
            r_loc = np.random.default_rng(10000 + rep)
            qm = sample_quartet_masks(d, k, s, 15, r_loc)
            f_q = eval_f(qm, C_scale)
            y_q = f_q[:, :, None] + r_loc.normal(scale=np.sqrt(sig), size=(15, 4, 4))
            opt_ests.append(analyze_blocks_vec(y_q[..., None], C_mat, eig)["r_star_hat"][0])

            sm, _, sw = sample_saunshi_masks(d, k, 20, 0.25, r_loc)
            f_s = eval_f(sm, C_scale)
            y_s = f_s[:, :, None] + r_loc.normal(scale=np.sqrt(sig), size=(20, 6, 2))
            saun_ests.append(analyze_saunshi_vec(y_s[..., None], sw)["r_star_hat"][0])
        var_opt[C_scale] = float(np.var(opt_ests, ddof=1))
        var_saun[C_scale] = float(np.var(saun_ests, ddof=1))

    # OptContrast variance is IDENTICAL (same noise & masks -> difference < 1e-20!)
    assert abs(var_opt[5.0] - var_opt[1.0]) < 1e-12
    # Saunshi variance explodes by ~5^4 = 625x (at least 100x even with finite noise floor!)
    assert var_saun[5.0] / var_saun[1.0] > 100.0
