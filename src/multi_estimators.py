"""Vectorized multi-target slice estimators for amortized model-retraining audits.

Each trained model is evaluated simultaneously across T test targets (e.g., 200
stratified CIFAR-10 test points or all 10,000 test points), matching the exact
scalar formulas in ``src/estimators.py`` to floating-point precision.
"""

from __future__ import annotations

from itertools import product
import numpy as np
from scipy.stats import f as f_dist, t as t_dist

from src.spectral import contrast_eigenvalues, select_optimal_scale, walsh_cube_eigenvalues


def _u_stat(x: np.ndarray) -> np.ndarray:
    """Within-replicate unbiased U-statistic for squared mean along axis=-2 (R axis).

    x has shape (..., R, T). Returns shape (..., T).
    """
    r = x.shape[-2]
    return x.mean(axis=-2) ** 2 - x.var(axis=-2, ddof=1) / r


def _variance_vec(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized unbiased Var(f), jackknife pseudovalues, and sigma^2.

    Parameters
    ----------
    y : ndarray of shape (M, V, R, T)
        Observed responses across M independent blocks, V vertices, R replicates, T targets.

    Returns
    -------
    var_f : (T,) unbiased systematic variance estimate
    pseudo : (M, T) delete-one jackknife pseudovalues for var_f
    sigma2 : (T,) pooled within-vertex noise variance estimate
    """
    m = y.shape[0]
    grand = y.mean(axis=(0, 1, 2), keepdims=True)
    z = y - grand
    # a[m, t] = mean over vertices of U(z[m, v, :, t])
    a = _u_stat(z).mean(axis=1)  # (M, T)
    b = z.mean(axis=(1, 2))  # (M, T)
    ss = np.sum(b * b, axis=0)  # (T,)
    var_f = a.mean(axis=0) + ss / (m * (m - 1))
    pseudo = a + (2.0 * b * b - ss[None, :] / (m - 1)) / (m - 2)
    sigma2 = y.var(axis=2, ddof=1).mean(axis=(0, 1))
    return var_f, pseudo, sigma2


def design_matrix_and_eigs(d: int, k: int, q: int, s: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Return contrast matrix C (rank x 2^q), nonlinear spectrum eig, and swap size s."""
    if q == 2:
        if s is None:
            s = select_optimal_scale(d, k)[0]
        C = np.array([[1.0, -1.0, -1.0, 1.0]])
        eig = contrast_eigenvalues(d, k, s)
        return C, eig, int(s)
    # General 2^q embedded Walsh cube using all orders >= 2
    if s is None:
        s = k // q
    bits = np.array(list(product(range(2), repeat=q)), dtype=int)
    rows = bits[bits.sum(axis=1) >= 2]
    C = ((-1.0) ** (rows @ bits.T)) / np.sqrt(2**q)
    eig = walsh_cube_eigenvalues(d, k, s) if q == 3 else np.array([0.0, 0.0, 1.0])
    return C, eig, int(s)


def sample_quartet_masks(d: int, k: int, s: int, M: int, rng: np.random.Generator) -> np.ndarray:
    """Sample M independent 4-vertex exchange quartets of exact size k on [d].

    Returns integer index array of shape (M, 4, k).
    """
    if not (1 <= 2 * s <= min(k, d - k)):
        raise ValueError(f"Invalid (d={d}, k={k}, s={s})")
    out = np.empty((M, 4, k), dtype=np.int32)
    for m in range(M):
        perm = rng.permutation(d)
        base = perm[:k]
        comp = perm[k:]
        a1, a2, rest = base[:s], base[s : 2 * s], base[2 * s :]
        b1, b2 = comp[:s], comp[s : 2 * s]
        out[m, 0] = np.concatenate([rest, a1, a2])
        out[m, 1] = np.concatenate([rest, a1, b2])
        out[m, 2] = np.concatenate([rest, b1, a2])
        out[m, 3] = np.concatenate([rest, b1, b2])
    return out


def sample_cube_masks(d: int, k: int, q: int, M: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample M independent 2^q embedded Walsh cubes partitioning k matched pairs evenly.

    Returns
    -------
    masks : int32 array of shape (M, 2^q, k)
    block_sizes : int array of length q
    """
    V = 1 << q
    sizes = np.array([k // q + int(i < (k % q)) for i in range(q)], dtype=int)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    bits = np.array(list(product(range(2), repeat=q)), dtype=int)
    masks = np.empty((M, V, k), dtype=np.int32)
    for m in range(M):
        perm = rng.permutation(d)
        inside = perm[:k]
        outside = perm[k : 2 * k]
        for v_idx in range(V):
            parts = []
            for j in range(q):
                lo, hi = offsets[j], offsets[j + 1]
                parts.append(outside[lo:hi] if bits[v_idx, j] else inside[lo:hi])
            masks[m, v_idx] = np.concatenate(parts)
    return masks, sizes


def sample_saunshi_masks(
    d: int, k: int, M: int, rho: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample M independent 3-pair superblocks (6 vertices each) for slice-adapted Saunshi23.

    Returns
    -------
    masks : int32 array of shape (M, 6, k)
    distances : int array of length 3
    weights : float64 array of length 3 (Vandermonde slope weights at rho=0)
    """
    radius = k * (d - k) / d
    distances = np.rint(radius * (1.0 - np.array([0.0, rho, 2.0 * rho]))).astype(int)
    if len(set(distances)) < 3 or int(distances.min()) < 1:
        raise ValueError(f"Infeasible Saunshi grid distances={distances} for d={d}, k={k}, rho={rho}")
    grid = 1.0 - distances / radius
    weights = np.linalg.solve(np.vstack([np.ones(3), grid, grid**2]), np.array([0.0, 1.0, 0.0]))
    masks = np.empty((M, 6, k), dtype=np.int32)
    for m in range(M):
        for j, r in enumerate(distances):
            perm = rng.permutation(d)
            masks[m, 2 * j] = perm[:k]
            masks[m, 2 * j + 1] = perm[r : r + k]
    return masks, distances, weights


def analyze_blocks_vec(
    y: np.ndarray,
    C: np.ndarray,
    eig: np.ndarray,
    rng: np.random.Generator | None = None,
    ci: str = "t",
    n_boot: int = 1999,
) -> dict[str, np.ndarray]:
    """Vectorized analysis matching ``src.estimators.analyze_blocks`` across T targets.

    Parameters
    ----------
    y : ndarray of shape (M, V, R, T)
    C : ndarray of shape (rank, V) with orthogonal equal-norm rows
    eig : 1D ndarray of spectral weights (index 0, 1, ..., k)
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 3:
        y = y[..., None]
    m, v, r, T = y.shape
    if m < 3 or r < 2:
        raise ValueError("Need M >= 3 blocks and R >= 2 replicates")
    C = np.asarray(C, dtype=float)
    rank = C.shape[0]
    norm = float(C[0] @ C[0])
    if not np.allclose(C @ C.T, norm * np.eye(rank)) or norm == 0.0:
        raise ValueError("Rows of C must be orthogonal with equal nonzero squared norm")

    # Contrasts z: (M, rank, R, T)
    z = np.einsum("hv,mvrt->mhrt", C, y)

    # Deterministic cancellation guard per target
    det = np.all(y == y[:, :, :1, :], axis=(0, 1, 2))  # (T,)
    max_y = np.max(np.abs(y), axis=(0, 1, 2))
    tol = 1e-11 * max_y * float(np.max(np.abs(C).sum(axis=1)))
    zero_det = det & (np.max(np.abs(z), axis=(0, 1, 2)) <= tol)
    if np.any(zero_det):
        z[:, :, :, zero_det] = 0.0

    # Block U-statistic scores q: (M, T)
    q = _u_stat(z).sum(axis=1)
    q_hat = q.mean(axis=0)
    q_se = q.std(axis=0, ddof=1) / np.sqrt(m)

    var_f, pseudo, sigma2 = _variance_vec(y)
    var_f_se = pseudo.std(axis=0, ddof=1) / np.sqrt(m)

    # Exact pooled Gaussian F-test
    ss1 = r * np.sum(z.mean(axis=2) ** 2, axis=(0, 1)) / norm  # (T,)
    df1 = m * rank
    ss2 = np.where(det, 0.0, sigma2 * m * v * (r - 1))
    df2 = m * v * (r - 1)
    p_value = np.empty(T, dtype=float)
    for idx in range(T):
        if ss2[idx] == 0.0:
            p_value[idx] = 1.0 if ss1[idx] == 0.0 else 0.0
        else:
            p_value[idx] = float(f_dist.sf((ss1[idx] / df1) / (ss2[idx] / df2), df1, df2))

    # Sampling CI for Q
    t_crit = float(t_dist.ppf(0.975, m - 1))
    if ci == "t":
        ci_q_lo = q_hat - t_crit * q_se
        ci_q_hi = q_hat + t_crit * q_se
    elif ci == "percentile-t":
        if rng is None:
            rng = np.random.default_rng(0)
        ci_q_lo = np.empty(T, dtype=float)
        ci_q_hi = np.empty(T, dtype=float)
        idx_boot = rng.integers(0, m, size=(n_boot, m))
        for j in range(T):
            if q_se[j] == 0.0:
                ci_q_lo[j] = ci_q_hi[j] = q_hat[j]
                continue
            sample = q[idx_boot, j]
            sd = sample.std(axis=1, ddof=1) / np.sqrt(m)
            valid = sd > 0
            if np.count_nonzero(valid) < 0.95 * n_boot:
                ci_q_lo[j] = ci_q_hi[j] = np.nan
            else:
                zz = (sample[valid].mean(axis=1) - q_hat[j]) / sd[valid]
                q_hi_stud, q_lo_stud = np.quantile(zz, [0.975, 0.025])
                ci_q_lo[j] = q_hat[j] - q_se[j] * q_hi_stud
                ci_q_hi[j] = q_hat[j] - q_se[j] * q_lo_stud
    else:
        raise ValueError(f"Unsupported ci={ci}")

    lo = float(np.min(eig[2:]))
    hi = float(np.max(eig[2:]))
    blind = lo <= 1e-14
    scale = float(eig[2]) if blind else 0.5 * (lo + hi)

    r_star_hat = q_hat / scale
    r_star_lo = q_hat / hi if blind else np.minimum(q_hat / hi, q_hat / lo)
    r_star_hi = np.full(T, np.inf) if blind else np.maximum(q_hat / hi, q_hat / lo)
    ci_lo = ci_q_lo / hi
    ci_hi = np.full(T, np.inf) if blind else np.maximum(0.0, ci_q_hi) / lo

    # Ratio R^2_add = 1 - R_* / Var(f) with Fieller CI and screening Var_hat(f) > 2*SE
    screened = (var_f <= 2.0 * var_f_se) | blind
    r2_add_hat = np.full(T, np.nan)
    r2_ci_lo = np.full(T, np.nan)
    r2_ci_hi = np.full(T, np.nan)
    c_sq = t_crit**2
    for j in range(T):
        if screened[j]:
            continue
        cov = np.cov(q[:, j], pseudo[:, j]) / m
        vx, vxy, vy = float(cov[0, 0]), float(cov[0, 1]), float(cov[1, 1])
        a_val, v_val = float(q_hat[j]), float(var_f[j])
        A = v_val * v_val - c_sq * vy
        B_coef = a_val * v_val - c_sq * vxy
        C_coef = a_val * a_val - c_sq * vx
        if A <= 0.0:
            L_rat, H_rat = -np.inf, np.inf
        else:
            half = np.sqrt(max(0.0, B_coef * B_coef - A * C_coef))
            L_rat, H_rat = (B_coef - half) / A, (B_coef + half) / A
        r2_add_hat[j] = 1.0 - a_val / (scale * v_val)
        r2_ci_lo[j] = 1.0 - max(H_rat / lo, H_rat / hi)
        r2_ci_hi[j] = 1.0 - min(L_rat / lo, L_rat / hi)

    return dict(
        q_hat=q_hat,
        q_se=q_se,
        r_star_hat=r_star_hat,
        r_star_lo=r_star_lo,
        r_star_hi=r_star_hi,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        sigma2_hat=sigma2,
        var_f_hat=var_f,
        var_f_se=var_f_se,
        w1_hat=var_f - r_star_hat,
        r2_add_hat=r2_add_hat,
        r2_ci_lo=r2_ci_lo,
        r2_ci_hi=r2_ci_hi,
        r2_add_screened=screened,
        p_value=p_value,
        reject_05=p_value <= 0.05,
        spectral_lo=np.full(T, lo),
        spectral_hi=np.full(T, hi),
        spectral_scale=np.full(T, scale),
    )


def analyze_saunshi_vec(y: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorized replicate-debiased, mean-centered Saunshi23 slice estimator.

    Parameters
    ----------
    y : ndarray of shape (M, 6, 2, T)
    weights : ndarray of shape (3,) from ``sample_saunshi_masks``
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 3:
        y = y[..., None]
    m, v, r, T = y.shape
    if v != 6 or r != 2 or m < 3:
        raise ValueError("Saunshi23 expects shape (M>=3, 6, 2, T)")

    var_f, pseudo, sigma2 = _variance_vec(y)
    a = y.mean(axis=2)  # (M, 6, T)
    a = a - a.mean(axis=0, keepdims=True)
    cross = a[:, 0::2, :] * a[:, 1::2, :]  # (M, 3, T)
    cp = (m * cross - cross.sum(axis=0, keepdims=True) / (m - 1)) / (m - 2)  # (M, 3, T)
    # q[m, t] = pseudo[m, t] - sum_j cp[m, j, t] * weights[j]
    q = pseudo - np.einsum("mjt,j->mt", cp, weights)

    r_star_hat = q.mean(axis=0)
    se = q.std(axis=0, ddof=1) / np.sqrt(m)
    t_crit = float(t_dist.ppf(0.975, m - 1))
    p_value = np.where(se > 0.0, t_dist.sf(r_star_hat / np.where(se > 0.0, se, 1.0), m - 1), (r_star_hat <= 0.0).astype(float))
    ci_lo = r_star_hat - t_crit * se
    ci_hi = r_star_hat + t_crit * se
    var_f_se = pseudo.std(axis=0, ddof=1) / np.sqrt(m)
    screened = var_f <= 2.0 * var_f_se
    r2_add_hat = np.where(screened, np.nan, 1.0 - r_star_hat / np.where(screened, 1.0, var_f))
    return dict(
        r_star_hat=r_star_hat,
        r_star_se=se,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        sigma2_hat=sigma2,
        var_f_hat=var_f,
        var_f_se=var_f_se,
        r2_add_hat=r2_add_hat,
        r2_add_screened=screened,
        p_value=p_value,
        reject_05=p_value <= 0.05,
    )


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out
