"""Small-block interval sensitivity. Run python -m scripts.noisy_bootstrap."""

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from .noisy import (
    CFG,
    OUT,
    SEED,
    N,
    _u,
    analyze,
    design,
    draw,
    make_dgp,
    task_hash,
    variance,
)


def sensitivity(spec):
    # Independent design replicates at the fixed B=256 and R=6.
    stream = task_hash(
        {
            "stage": "noisy_bootstrap",
            "model": spec,
            "method": "OptContrast",
            "B": 256,
            "R": 6,
        }
    )
    gens = [
        np.random.default_rng(np.random.SeedSequence([SEED, stream, i]))
        for i in range(N)
    ]
    model = make_dgp(**spec)
    m = 10
    y = draw(gens, m, 6, model, "OptContrast")
    C, eig = design("OptContrast")
    q = _u(C @ y).reshape(N, m)
    lo, hi = min(eig[2:]), max(eig[2:])
    mu = q.mean(1)
    se = q.std(1, ddof=1) / np.sqrt(m)
    nboots = CFG["inference"]["bootstrap_draws"]
    bca = np.empty((N, 2))
    student = np.empty((N, 2))
    z = norm.ppf([0.025, 0.975])
    for i, g in enumerate(gens):
        # Acceleration for a sample mean from centered block observations.
        u = q[i] - mu[i]
        acc = np.sum(u**3) / (6 * np.sum(u**2) ** 1.5)
        samples = g.choice(q[i], size=(nboots, m))
        means = samples.mean(1)
        z0 = norm.ppf(((means < mu[i]).mean() + (means <= mu[i]).mean()) / 2)
        bca[i] = np.quantile(means, norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))))
        seb = samples.std(1, ddof=1) / np.sqrt(m)
        student[i] = mu[i] - se[i] * np.quantile((means - mu[i]) / seb, [0.975, 0.025])
    out = analyze(y, "OptContrast")
    var, pseudo, _ = variance(y)
    ratio = mu / var
    width = (
        t.ppf(0.975, m - 1)
        * (q - ratio[:, None] * pseudo).std(1, ddof=1)
        / (np.sqrt(m) * var)
    )
    keep = np.isfinite(out["r2_add_hat"])
    rows = []
    for name, L, U, truth, idx in [
        ("t", out["ci_lo"], out["ci_hi"], model.R_star, np.ones(N, bool)),
        (
            "bca",
            bca[:, 0] / hi,
            np.maximum(0, bca[:, 1]) / lo,
            model.R_star,
            np.ones(N, bool),
        ),
        (
            "percentile-t",
            student[:, 0] / hi,
            np.maximum(0, student[:, 1]) / lo,
            model.R_star,
            np.ones(N, bool),
        ),
        ("fieller", out["r2_ci_lo"], out["r2_ci_hi"], model.R2_add, keep),
        (
            "delta",
            1 - np.maximum((ratio + width) / lo, (ratio + width) / hi),
            1 - np.minimum((ratio - width) / lo, (ratio - width) / hi),
            model.R2_add,
            keep,
        ),
    ]:
        assert not np.isnan(L[idx] + 0).any() and not np.isnan(U[idx] + 0).any()
        rows.append(
            {
                "family": model.family,
                "variance": model.variance,
                "task_hash": stream,
                "budget_B": 256,
                "R": 6,
                "ci": name,
                "N": N,
                "n_retained": idx.sum(),
                "coverage": ((L[idx] <= truth) & (truth <= U[idx])).mean(),
                "unbounded": np.isinf(U[idx]).sum(),
                "median_width": np.median(U[idx] - L[idx]),
            }
        )
    return rows


if __name__ == "__main__":
    data = []
    for spec in [
        {"scenario": 5},
        {"scenario": 8, "variance": 1.0},
        {"scenario": 8, "variance": 0.02},
    ]:
        data.extend(sensitivity(spec))
    pd.DataFrame(data).to_csv(OUT / "noisy_bootstrap.csv", index=False)
