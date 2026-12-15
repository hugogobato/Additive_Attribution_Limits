"""Normalized Johnson eigenvalues and exchange designs. Arrays include degree 0."""

import csv
from functools import lru_cache
from math import comb, log, ceil
from operator import index
import numpy as np


def _check(d, k, r):
    if not 0 <= r <= k <= d - k:
        raise ValueError("require 0 <= r <= k <= d/2 (complement first)")


def _prefix(d, k, r, L):
    """Exact rational degree recurrence, rounding each output only once."""
    out = np.empty(L + 1)
    out[0] = 1
    prev, cur, den = 1, 1, 1
    for j in range(L):
        t = d - 2 * j
        a = (k - j) * (d - k - j) * (d + 1 - j) * (t + 2)
        c = j * (k + 1 - j) * (d + 1 - k - j) * t
        nxt = a * cur + c * (cur - prev) - r * t * (t + 1) * (t + 2) * cur
        prev, cur, den = cur * a, nxt, den * a
        out[j + 1] = cur / den
    return out


def _cut(d, k, r):
    # Probability that all paired bits differ, conditional on both margins.
    u = (1 - r / k) * (1 - r / (d - k)) + (r / k) * (r / (d - k))
    if u >= 1:
        return k
    return 0 if not u else ceil((log((k + 1) * (d - k + 1)) + 40) / (-log(u)))


def eberlein_norm_exact(d, k, r, l):
    d, k, r, l = map(index, (d, k, r, l))
    _check(d, k, r)
    if not 0 <= l <= k:
        raise ValueError("invalid degree")
    if r == 0:
        return 1.0
    if d == 2 * k and r > k // 2:
        return (-1) ** l * eberlein_norm_exact(d, k, k - r, l)
    if d > 5000 and l > _cut(d, k, r):
        return 0.0
    if l <= 256:
        return _prefix(d, k, r, l)[-1]
    lo = max(0, r - k + l)
    return sum(
        (-1) ** j * comb(l, j) * comb(k - l, r - j) * comb(d - k - l, r - j)
        for j in range(lo, min(r, l) + 1)
    ) / (comb(k, r) * comb(d - k, r))


def _mu(d, k, r, L):
    d, k, r, L = map(index, (d, k, r, L))
    _check(d, k, r)
    if r == 0:
        return np.ones(L + 1)
    if d == 2 * k and r > k // 2:
        out = _mu(d, k, k - r, L)
        out[1::2] *= -1
        return out
    n = min(L, _cut(d, k, r))
    if n <= 800:
        out = np.zeros(L + 1)
        out[: n + 1] = _prefix(d, k, r, n)
        return out
    if r <= 128:
        # Distance recurrence for very local swaps.
        j = np.arange(L + 1, dtype=np.longdouble)
        delta = j * (d - j + 1)
        prev = cur = np.ones_like(j)
        for i in range(r):
            prev, cur = (
                cur,
                cur + (i * i * (cur - prev) - delta * cur) / ((k - i) * (d - k - i)),
            )
        return np.asarray(cur, float)
    # Exact integer recurrence scaled by valency (integer adjacency eigenvalues).
    val = comb(k, r) * comb(d - k, r)
    prev = cur = val
    out = np.zeros(L + 1)
    out[0] = 1
    for j in range(n):
        t = d - 2 * j
        a = (k - j) * (d - k - j) * (d + 1 - j) * (t + 2)
        c = j * (k + 1 - j) * (d + 1 - k - j) * t
        prev, cur = cur, cur + (c * (cur - prev) - r * t * (t + 1) * (t + 2) * cur) // a
        out[j + 1] = cur / val
    return out


def contrast_eigenvalues(d, k, s, l_max=None):
    d, k, s = map(index, (d, k, s))
    _check(d, k, 2 * s)
    L = k if l_max is None else l_max
    if not 1 <= s or not 0 <= L <= k:
        raise ValueError("invalid scale or degree")
    v = 4 - 8 * _mu(d, k, s, L) + 4 * _mu(d, k, 2 * s, L)
    v[:2] = 0
    if L >= 2:
        v[2] = 8 * s * s * (d - 1) * (d - 2) / (k * (k - 1) * (d - k) * (d - k - 1))
    return v


def walsh_cube_eigenvalues(d, k, s):
    """Sum of squared orthonormal Walsh coefficients of weights 2 and 3."""
    _check(d, k, 3 * s)
    # Sum Krawtchouk rows 2 and 3, indexed by distance.
    v = 4 - 6 * _mu(d, k, s, k) + 2 * _mu(d, k, 3 * s, k)
    v[:2] = 0
    return v


def analytic_scale(d, k):
    return min(k // 2, round(2 * k * (d - k) / (3 * d)))


@lru_cache(None)
def select_optimal_scale(d, k):
    """Global grid search with trace and low-degree pruning."""
    d, k = map(index, (d, k))
    _check(d, k, 2)
    start = analytic_scale(d, k)
    best = np.inf
    # Average eigenvalue including constant and linear degrees is 4.
    scales = np.arange(1, k // 2 + 1, dtype=float)
    # Use the same degree recurrence vectorized through degree three.
    p = np.ones(2 * len(scales))
    r = np.r_[scales, 2 * scales]
    u = 1 - r * d / (k * (d - k))
    bound = np.full_like(scales, np.inf)
    for j in range(1, min(k, 3)):
        t = d - 2 * j
        A = (k - j) * (d - k - j) * (d + 1 - j) * (t + 2)
        C = j * (k + 1 - j) * (d + 1 - k - j) * t
        p, u = u, u + (C * (u - p) - r * t * (t + 1) * (t + 2) * u) / A
        bound = np.minimum(bound, 4 - 8 * u[: len(scales)] + 4 * u[len(scales) :])
    for s in [start] + [int(i + 1) for i in np.argsort(-bound) if i + 1 != start]:
        if s != start and bound[s - 1] + 1e-11 < 4 / best:
            break
        vals = contrast_eigenvalues(d, k, s)[2:]
        lo, hi = float(vals.min()), float(vals.max())
        if lo > 0 and hi / lo < best:
            best = hi / lo
            result = s, lo, hi, (lo + hi) / 2, (hi - lo) / (hi + lo)
    return result


if __name__ == "__main__":
    with open("docs/spectral_table.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            "d,p_target,k,p_actual,s_rule,s_opt,lambda_min,lambda_max,lambda_mid,worst_rel_bias,ratio".split(
                ","
            )
        )
        for d in (32, 64, 128, 512, 5000, 50000):
            for p in (0.1, 0.2, 0.25, 0.5):
                k = round(p * d)
                res = select_optimal_scale(d, k)
                writer.writerow(
                    [d, p, k, k / d, analytic_scale(d, k), *res, res[2] / res[1]]
                )
