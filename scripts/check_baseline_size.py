"""Exploratory null diagnostics, run as python -m scripts.check_baseline_size."""

import numpy as np
from src.estimators import fit_and_test


def check(method, noise):
    rng = np.random.default_rng(20260419)
    b = rng.normal(size=64)
    b -= b.mean()
    b /= np.linalg.norm(b) * np.sqrt(16 / 63)

    def oracle(S, seed):
        return (
            2
            + b[S].sum()
            + (
                0.5 * rng.normal()
                if noise == "gaussian"
                else np.sqrt(0.15) * rng.standard_t(5)
            )
        )

    results = [fit_and_test(oracle, 64, 32, 256, rng, method) for _ in range(500)]
    print(
        method,
        noise,
        sum(x["reject_05"] for x in results),
        np.mean([x["r_star_hat"] for x in results]),
    )


if __name__ == "__main__":
    for method in ["Saunshi23", "SaunshiTuned", "OLS-LOF"]:
        for noise in ["gaussian", "t5"]:
            check(method, noise)
