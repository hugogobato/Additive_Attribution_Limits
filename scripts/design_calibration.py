"""Analytic design checks. No training or outcome draws."""

from itertools import product
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from src.spectral import _mu


@lru_cache(None)
def cube(d, k, q, moving=None):
    # Split pairs across directions as evenly as possible. Last k-moving fixed.
    if moving is None:
        moving = k
    s = np.arange(q) < moving % q
    sizes = moving // q + s.astype(int)
    bits = np.array(list(product((0, 1), repeat=q)))
    h = (-1.0) ** (bits @ bits.T)
    # Spectrum of each unit Walsh row under random relabeling
    radii = bits @ sizes
    U = {int(r): _mu(d, k, int(r), k) for r in set(radii)}
    eig = h @ np.stack([U[r] for r in radii])
    z = bits.sum(axis=1)
    weights = np.stack([eig[z == i].mean(axis=0) for i in range(2, q + 1)])
    counts = np.bincount(z)[2:]
    assert np.max(np.abs(weights[:, :2])) < 1.0e-8 and weights.min() > -1.0e-8
    return sizes, bits, h, z, weights, counts


def solve(d, k, q, moving=None):
    sizes, _, _, _, w, n = cube(d, k, q, moving)
    a = w[:, 2:].T
    # Chebyshev fit. For a single beta (same for all directions), plain residual.
    m = a.sum(axis=1) if len(n) == 1 else a @ n
    delta = (m.max() - m.min()) / (m.max() + m.min())
    eff = m[:2] / (np.sqrt(n.sum() * 2**q))
    fit = linprog(
        np.r_[np.zeros(q - 1), 1.0],
        A_ub=np.column_stack((np.vstack((a, -a)), -np.ones(2 * len(a)))),
        b_ub=np.r_[np.ones(len(a)), -np.ones(len(a))],
        bounds=(0, None),
    )
    t = fit.x[:-1]
    eff2 = (a @ t)[:2] / np.sqrt((t * t / n).sum() * 2**q)
    return sizes, delta, eff, fit.fun, eff2, t / n


if __name__ == "__main__":
    for d, k in [(128, 64), (1024, 512), (128, 32), (1024, 256)]:
        for q in range(2, 8):
            args = (d, k, q, round(4 * k * (1 - k / d) / 3) if q == 2 else k)
            print(d, k, q, *[np.round(r, 5) for r in solve(*args)])
