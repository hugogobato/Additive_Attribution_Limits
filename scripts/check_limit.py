"""Falsify the cubic bound on a full integer grid. Check all-degree convergence."""

from math import comb
from fractions import Fraction as F
import numpy as np
from scipy.stats import binom
from src.spectral import _mu, select_optimal_scale


def cubic(d, k):
    h = d - k
    two = F(1, k * (k - 1)) + F(2, k * h) + F(1, h * (h - 1))
    pure = F(1, k * (k - 1) * (k - 2)) + F(1, h * (h - 1) * (h - 2))
    mixed = F(1, k * (k - 1) * h) + F(1, h * (h - 1) * k)
    v = 3 * (two + pure + mixed)
    w = pure + 3 * mixed
    return w, 2 * v / (3 * w)


def exact():
    n = 0
    for d in range(6, 65):
        for k in range(3, d // 2 + 1):
            w, t = cubic(d, k)
            if d == 2 * k:
                assert t == k
            mu = [
                F(
                    sum(
                        (-1) ** j
                        * comb(3, j)
                        * comb(k - 3, r - j)
                        * comb(d - k - 3, r - j)
                        for j in range(min(3, r) + 1)
                    ),
                    comb(k, r) * comb(d - k, r),
                )
                for r in range(k + 1)
            ]
            for a in range(1, k):
                for b in range(1, k - a + 1):
                    z = 4 * (1 - mu[a] - mu[b] + mu[a + b])
                    assert z == 12 * w * a * b * (t - a - b)
                    assert 0 <= z <= 12 * w * (t / 3) ** 3
                    n += 1
    print(n, "integer cubic identities, bounds and nonnegativity passed")


def spectrum(d, k):
    w, t = cubic(d, k)
    c = 12 * w * (t / 3) ** 3
    bound = max(0, (4 - float(c)) / (4 + float(c)))
    u = 2 * (1 - k / d) / 3
    r = np.arange(k + 1)
    p1 = binom.pmf(r, k, u)
    p2 = binom.pmf(r, k, 2 * u)
    # Total absolute error from skipped weights <= 12*(k+1)*1e-17.
    vals = np.full(k + 1, 4.0)
    for i in np.flatnonzero(p1 + p2 > 1.0e-17):
        vals += (4 * p2[i] - 8 * p1[i]) * _mu(d, k, int(i), k)
    lo = vals[2:].min()
    hi = vals[2:].max()
    print(
        d,
        k,
        "analytic lower, equal optimum, iid",
        *map(
            lambda x: round(x, 7),
            [bound, select_optimal_scale(d, k)[4], (hi - lo) / (hi + lo)],
        ),
    )
    assert (hi - lo) / (hi + lo) > bound - 1e-10


if __name__ == "__main__":
    exact()
    for d in [64, 128, 256, 512, 1024, 2048]:
        for k in [d // 4, 3 * d // 8, d // 2]:
            spectrum(d, k)
