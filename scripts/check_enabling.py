"""Independent integer spectrum check and leave-one-block variance verification."""

from math import comb
import numpy as np
from src.spectral import _mu, select_optimal_scale, contrast_eigenvalues
from src.estimators import _variance


def direct(d, k, r, l):
    return sum(
        (-1) ** j * comb(l, j) * comb(k - l, r - j) * comb(d - k - l, r - j)
        for j in range(max(0, r - k + l), min(l, r) + 1)
    ) / (comb(k, r) * comb(d - k, r))


if __name__ == "__main__":
    rng = np.random.default_rng(991)
    err = []
    for d, k in [
        (64, 17),
        (70, 7),
        (128, 32),
        (128, 64),
        (256, 64),
        (1024, 256),
        (1024, 512),
    ]:
        s, lo, hi, mid, bias = select_optimal_scale(d, k)
        ratio = []
        for r in range(1, k // 2 + 1):
            v = contrast_eigenvalues(d, k, r)[2:]
            ratio.append(v.max() / v.min() if v.min() > 0 else np.inf)
        assert np.isclose(min(ratio), hi / lo, atol=1e-13, rtol=0)
        for r in set((1, s, 2 * s, k, k // 2)):
            v = _mu(d, k, r, k)
            for l in set(
                [0, 1, 2, 3, k // 2, k - 1, k, *map(int, rng.integers(k + 1, size=8))]
            ):
                err.append(abs(v[l] - direct(d, k, r, l)))
        print(d, k, s, round(bias, 7))
    assert max(err) < 1e-13
    print(len(err), "direct checks, max error", max(err))
    y = rng.normal(size=(13, 4, 6)) + 5

    def direct_var(y):
        M, V, R = y.shape
        z = y.mean(axis=(1, 2))
        return np.mean(
            [
                np.mean(y[:, :, a] * y[:, :, b])
                for a in range(R)
                for b in range(R)
                if a != b
            ]
        ) - np.mean([z[i] * z[j] for i in range(M) for j in range(M) if i != j])

    var, pseudo, sig = _variance(y)
    assert abs(var - direct_var(y)) < 1e-12
    pv = [
        len(y) * var - (len(y) - 1) * direct_var(np.delete(y, i, axis=0))
        for i in range(len(y))
    ]
    print("Delete-block max error", max(abs(pseudo - pv)))
    assert max(abs(pseudo - pv)) < 1e-11
