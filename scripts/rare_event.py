"""Exact power for projected AND / OR on the balanced slice. Zero simulated responses."""

from math import comb, log, ceil
import numpy as np
from scipy.stats import binom, f, ncf, hypergeom
from src.spectral import select_optimal_scale
from src.dgps import make_dgp

d, k, j = 128, 64, 8
s, L, H, c, _ = select_optimal_scale(d, k)
R = 6
sig = 0.25
base = comb(k, j) / comb(d, j)
active = 4 * (comb(k, j) - 2 * comb(k - s, j) + comb(k - 2 * s, j)) / comb(d, j)
# Projection uses only the number present among the eight distinguished bits.
var = base * (1 - base) - (base * (j - j * k / d)) ** 2 / hypergeom.var(d, k, j)
amp2 = 0.1 / var
calc = 0
from src.spectral import contrast_eigenvalues

for tag in ("and", "or"):
    model = make_dgp(9, d, k, family=tag)
    eig = contrast_eigenvalues(d, k, s)
    Q = sum(w * eig[i] for i, w in model.spectrum.items())
    assert abs(Q - amp2 * active) < 1e-10
    print(tag, "Q", Q, "E[estimate]", Q / c)
print("mask event", base, "active contrast", active, "amplitude", amp2**0.5)
for m in [10, 16, 32, 64, 128, 256]:
    n = np.arange(m + 1)
    a, b = m, 4 * m * (R - 1)
    w = binom.pmf(n, m, active)
    power = w @ (1 - ncf.cdf(f.isf(0.05, a, b), a, b, n * R * amp2 / (4 * sig)))
    upper = 1 - 0.95 * (1 - active) ** m
    assert power <= upper + 1e-10
    print(m, "inactive", (1 - active) ** m, "power", power, "upper", upper)
print("necessary blocks at 80%", ceil(log(0.2 / 0.95) / log(1 - active)))
