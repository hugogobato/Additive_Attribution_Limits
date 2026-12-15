"""Fixed-size subset models. Section 8.2 numbering, population calibration."""

from dataclasses import dataclass
from itertools import combinations
from math import comb, prod, sqrt

import numpy as np


def _group(d, k, family, rng):
    """Exact marginal law on the first eight inclusion indicators.

    Projection to degree <= j preserves invariance under permutations of
    coordinates outside the group. Any such polynomial restricts to a
    polynomial of degree <= j on the group (outside count = k - group count).
    """
    codes = np.arange(256)
    bits = ((codes[:, None] >> np.arange(8)) & 1).astype(float)
    counts = bits.sum(axis=1).astype(int)
    weights = np.array(
        [comb(d - 8, k - c) / comb(d, k) if 0 <= k - c <= d - 8 else 0 for c in counts]
    )
    if family == "neural":
        # One gradient step from zero readout on a fixed tanh hidden layer.
        # Training points are two synthetic blobs, query near the boundary.
        labels = np.repeat([-1.0, 1.0], 4)
        blobs = rng.normal(size=(8, 3)) + labels[:, None]
        hidden = rng.normal(size=(3, 12))
        features = np.tanh(blobs @ hidden)
        query = np.tanh(np.array([0.2, -0.1, 0.1]) @ hidden)
        margin = bits @ (labels * (features @ query)) / k
        raw = np.tanh(margin)
    else:
        threshold = {"threshold": 4, "and": 8, "or": 1}[family]
        raw = (counts >= threshold).astype(float)

    # Work only on feasible assignments. Nested weighted least squares
    # handles rank deficiencies on small slices and gives every W_j.
    active = weights > 0
    root = np.sqrt(weights[active])
    y = raw[active] * root
    columns, energies = [], {}
    previous = y
    for j in range(min(8, k, d - k) + 1):
        columns.extend(
            bits[active][:, ix].prod(axis=1) * root for ix in combinations(range(8), j)
        )
        design = np.column_stack(columns)
        resid = y - design @ np.linalg.lstsq(design, y, rcond=1e-12)[0]
        if j == 1:
            nonlinear = resid.copy()
        elif j >= 2:
            energies[j] = float(np.sum((previous - resid) ** 2))
        previous = resid
    norm = np.linalg.norm(nonlinear)
    if norm < 1e-12:
        raise ValueError("group signal is additive or constant on this slice")
    values = np.zeros(256)
    values[active] = nonlinear / (root * norm)
    return values, {j: e / norm**2 for j, e in energies.items()}


@dataclass
class SliceDGP:
    scenario: int
    d: int
    k: int
    family: str
    variance: float
    fraction: float
    sigma2: float
    noise: str
    mean: float
    b: np.ndarray
    terms: list
    table: np.ndarray | None
    spectrum: dict

    @property
    def R_star(self):
        return self.variance * self.fraction

    @property
    def R2_add(self):
        return 1 - self.fraction

    @property
    def W1(self):
        return self.variance * self.R2_add

    def components(self, masks):
        x = np.asarray(masks, dtype=float)
        linear = x @ self.b
        nonlinear = np.zeros_like(linear)
        if self.table is not None:
            index = (x[..., :8] @ (1 << np.arange(8))).astype(int)
            nonlinear += self.table[index]
        for degree, count, scale in self.terms:
            block = x[..., : 2 * degree * count]
            diff = block[..., ::2] - block[..., 1::2]
            products = diff.reshape((*linear.shape, count, degree)).prod(axis=-1)
            nonlinear += scale * products.sum(axis=-1)
        return linear, nonlinear

    def batch(self, masks):
        linear, nonlinear = self.components(masks)
        return self.mean + linear + nonlinear

    def noise_variance(self, masks):
        x = np.asarray(masks)
        if self.noise == "hetero":
            # Largest positive b gives positive correlation with f when W1>0.
            p = self.k / self.d
            return self.sigma2 + 0.15 * (x[..., self.b.argmax()] - p) / max(p, 1 - p)
        return np.full(x.shape[:-1], self.sigma2)

    def __call__(self, S, seed):
        mask = np.zeros(self.d)
        mask[S] = 1
        value = float(self.batch(mask))
        if self.sigma2 == 0:
            return value
        rng = np.random.default_rng(seed)
        z = rng.standard_t(4) / sqrt(2) if self.noise == "t4" else rng.normal()
        return value + sqrt(self.noise_variance(mask)) * z


def make_dgp(
    scenario,
    d=128,
    k=None,
    family=None,
    fraction=None,
    sigma2=None,
    variance=None,
    sparse=False,
    noise=None,
    seed=0,
    sparsity=None,
):
    """Construct a fixed response surface. Seed affects coefficients, not noise.

    Pair-difference products are harmonic by antisymmetry under each pair
    swap. Distinct terms within one degree have disjoint supports. Squared
    norm is the probability all pairs are split, 2^j (k)_j (d-k)_j / (d)_2j.
    Orthogonality across degrees allows reuse of coordinates in mixed models.
    """
    if k is None:
        k = d // 2
    if scenario not in range(1, 11) or not 2 <= k <= d - 2 or d < 8:
        raise ValueError("invalid scenario or slice")
    if family is None:
        family = {8: "single2", 9: "threshold"}.get(scenario, "diffuse2")
    if variance is None:
        variance = 0.02 if scenario == 8 else 1.0
    if fraction is None:
        fraction = 0.0 if scenario == 3 else 0.1
    if sigma2 is None:
        sigma2 = {1: 0.0, 4: 0.05}.get(scenario, 0.25)
    if noise is None:
        noise = "hetero" if scenario == 7 else "gaussian"
    if variance <= 0 or not 0 <= fraction <= 1 or sigma2 < 0:
        raise ValueError("invalid variance or fraction")
    if (scenario == 1 and sigma2 != 0) or (scenario == 3 and fraction != 0):
        raise ValueError("scenario 1 is noiseless, scenario 3 is additive")
    if noise not in ("hetero", "t4", "gaussian") or (
        noise == "hetero" and sigma2 != 0.25
    ):
        raise ValueError("hetero requires sigma2=.25, other options are t4 or gaussian")

    rng = np.random.default_rng(seed)
    b = np.zeros(d)
    n = 5 if sparse or (scenario == 4 and d == 256) else d
    if sparsity is not None:
        n = d if sparsity == "dense" else int(sparsity)
    if not 2 <= n <= d:
        raise ValueError("invalid additive sparsity")
    b[:n] = rng.normal(size=n)
    b[:n] -= b[:n].mean()
    b *= sqrt(variance * (1 - fraction) * d * (d - 1) / (k * (d - k))) / np.linalg.norm(
        b
    )
    mean = 2.0 if scenario == 3 else 0.0
    target = variance * fraction
    spectrum = {0: mean**2, 1: variance - target, 2: 0.0, 3: 0.0}
    terms, table = [], None
    degrees = {
        "diffuse2": (2,),
        "sparse2": (2,),
        "single2": (2,),
        "cubic": (3,),
        "mixed": (2, 3, 4),
    }
    if family in degrees:
        for j in degrees[family]:
            count = {"single2": 1, "sparse2": 10}.get(family, d // (2 * j))
            if 2 * j * count > d or j > min(k, d - k):
                raise ValueError("slice too small for requested harmonic family")
            norm2 = (
                2**j
                * prod((k - i) * (d - k - i) for i in range(j))
                / prod(d - i for i in range(2 * j))
            )
            spectrum[j] = target / len(degrees[family])
            terms.append((j, count, sqrt(spectrum[j] / (count * norm2))))
    elif family in ("threshold", "and", "or", "neural"):
        table, weights = _group(d, k, family, rng)
        table *= sqrt(target)
        spectrum.update({j: target * w for j, w in weights.items()})
    else:
        raise ValueError(f"unknown family {family}")
    return SliceDGP(
        scenario,
        d,
        k,
        family,
        variance,
        fraction,
        sigma2,
        noise,
        mean,
        b,
        terms,
        table,
        spectrum,
    )
