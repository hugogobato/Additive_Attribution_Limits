from itertools import combinations, product
from math import comb
from time import perf_counter
import numpy as np
from src.spectral import (
    eberlein_norm_exact,
    contrast_eigenvalues,
    select_optimal_scale,
    walsh_cube_eigenvalues,
    analytic_scale,
)


def test_all_subsets():
    X = np.zeros((924, 12), dtype=int)
    for i, S in enumerate(combinations(range(12), 6)):
        X[i, list(S)] = 1
    dist = 6 - X @ X.T
    F = np.stack(
        [np.prod(X[:, : 2 * j : 2] - X[:, 1 : 2 * j : 2], 1) for j in range(7)], 1
    )
    err = 0
    for r in range(7):
        ind = dist == r
        Z = ind @ F / comb(6, r) ** 2
        err = max(
            err,
            np.max(abs(Z - F * [eberlein_norm_exact(12, 6, r, j) for j in range(7)])),
        )
    print("max absolute error", err)
    assert err < 1e-12


def test_grid():
    for d in range(4, 65):
        for k in range(2, d // 2 + 1):
            best = select_optimal_scale(d, k)
            grid = [contrast_eigenvalues(d, k, s)[2:] for s in range(1, k // 2 + 1)]
            assert (
                abs(
                    best[2] / best[1] - min(max(v) / min(v) for v in grid if min(v) > 0)
                )
                < 1e-12
            )


def test_seed():
    for d, s, ratio in [(32, 6, 1.247), (128, 22, 1.105), (512, 86, 1.119)]:
        k = d // 2
        a = contrast_eigenvalues(d, k, 1)[2]
        b = contrast_eigenvalues(d, k, k // 4)[2]
        assert abs(a - 128 * (d - 1) / d**2 / (d - 2)) < 1e-14
        assert abs(b - 2 * (d - 1) / (d - 2)) < 1e-14
        assert not contrast_eigenvalues(d, k, k // 2)[1::2].any()
        j, lo, hi, *_ = select_optimal_scale(d, k)
        assert s == j != analytic_scale(d, k) and abs(hi / lo - ratio) < 0.0005
    assert select_optimal_scale(64, 17)[1] < 3.50
    assert select_optimal_scale(70, 7)[1] < 2.30


def test_large():
    tic = perf_counter()
    d = 50000
    k = d // 2
    s = select_optimal_scale(d, k)[0]
    v = contrast_eigenvalues(d, k, s)
    elapsed = perf_counter() - tic
    j = np.arange(13)
    tau = s / k
    print("50000 elapsed", elapsed)
    assert elapsed < 2 and np.isfinite(v).all()
    assert (
        np.max(abs(v[:13] - 4 * (1 - 2 * (1 - 2 * tau) ** j + (1 - 4 * tau) ** j)))
        < 0.001
    )
    for k in (5000, 25000):
        assert abs(eberlein_norm_exact(d, k, 1, k) + 1 / (d - k)) < 1e-13
        assert (
            abs(
                contrast_eigenvalues(d, k, 1)[k]
                - (4 + 8 / (d - k) + 4 / comb(d - k, 2))
            )
            < 1e-13
        )
    assert np.isfinite(select_optimal_scale(10**6, 500000)).all()


def test_integer_reference():
    for d, k, r, j in [
        (2000, 1000, 341, 17),
        (2000, 1000, 500, 500),
        (2000, 200, 90, 80),
        (128, 32, 5, 16),
    ]:
        exact = sum(
            (-1) ** i * comb(j, i) * comb(k - j, r - i) * comb(d - k - j, r - i)
            for i in range(min(j, r) + 1)
        ) / (comb(k, r) * comb(d - k, r))
        assert abs(eberlein_norm_exact(d, k, r, j) - exact) < 1e-15


def test_walsh():
    bits = np.array(list(product([0, 1], repeat=3)))
    C = (-1.0) ** (bits[bits.sum(1) >= 2] @ bits.T) / np.sqrt(8)
    r = np.sum(bits[:, None] != bits, 2)
    for j, x in enumerate(walsh_cube_eigenvalues(12, 6, 2)):
        vals = np.array([eberlein_norm_exact(12, 6, 2 * i, j) for i in range(4)])
        assert abs(np.trace(C @ vals[r] @ C.T) - x) < 1e-12
