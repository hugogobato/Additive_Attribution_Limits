import numpy as np
import pytest
from src.estimators import METHODS, fit_and_test, analyze_blocks
from src.spectral import contrast_eigenvalues, select_optimal_scale


@pytest.mark.parametrize("method", METHODS)
def test_budget(method):
    rng = np.random.default_rng(20260419)
    b = rng.normal(size=64)
    seeds = set()

    def oracle(S, seed):
        assert len(set(S)) == len(S) == 32 and min(S) >= 0 and max(S) < 64
        assert seed not in seeds
        seeds.add(seed)
        return 2 + b[S].sum()

    out = fit_and_test(oracle, 64, 32, 512, rng, method)
    assert 0 < len(seeds) == out["oracle_calls"] <= 512
    if method in (
        "OptContrast",
        "SingleSwap",
        "CompHalf",
        "SeedContrast",
        "Adaptive",
        "WalshCube",
        "Unreplicated",
    ):
        assert abs(out["q_hat"]) < 1e-12 and not out["reject_05"]
    if method == "Adaptive":
        assert out["M"] >= 16 and out["pilot_calls"] == 72
    if method == "OLS-LOF":
        assert out["p_value"] == 1
    if method in ("Ridge", "Lasso"):
        assert np.isnan(out["p_value"])


def test_unbiased():
    rng = np.random.default_rng(20260419)
    noise = np.random.default_rng(20260420)

    def oracle(S, seed):
        a, b, c, d = np.isin(np.arange(4), S).astype(int)
        return 2 + (a - b) * (c - d) + 0.5 * noise.normal()

    def run():
        out = fit_and_test(oracle, 64, 32, 256, rng)
        return out["sigma2_hat"], out["var_f_hat"], out["q_hat"]

    x = np.array([run() for _ in range(500)])
    v = 4 * 32**2 * 31**2 / (64 * 63 * 62 * 61)
    truth = [
        0.25,
        v,
        v * contrast_eigenvalues(64, 32, select_optimal_scale(64, 32)[0])[2],
    ]
    z = (x.mean(0) - truth) / x.std(0, ddof=1) * np.sqrt(len(x))
    print("means, truth, z:", x.mean(0), truth, z)
    assert np.max(abs(z)) < 3


@pytest.mark.parametrize("noise", ["gaussian", "t5", "hetero"])
def test_null(noise):
    rng = np.random.default_rng(np.random.SeedSequence([20260419, 23]))
    eig = contrast_eigenvalues(64, 32, 11)
    C = np.array([[1, -1, -1, 1]])
    n = 2000
    hits = 0
    for _ in range(n):
        a, b, c = rng.normal(size=(3, 32))
        means = np.stack([a, a + b, a + c, a + b + c], 1)[..., None] + 2
        y = (
            rng.standard_t(5, (32, 4, 2)) * np.sqrt(0.15)
            if noise == "t5"
            else rng.normal(size=(32, 4, 2)) * 0.5
        )
        if noise == "hetero":
            y *= np.where(means > 2, 0.5, 1.5)
        hits += analyze_blocks(
            means + y,
            C,
            eig,
            rng,
            noise_test="gaussian" if noise == "gaussian" else "sign",
        )["reject_05"]
    print(noise, hits, n, hits / n)
    assert 0.035 <= hits / n <= 0.065


@pytest.mark.parametrize("ci", ["t", "bca", "percentile-t"])
@pytest.mark.parametrize("ratio_ci", ["fieller", "delta"])
def test_inference(ci, ratio_ci):
    rng = np.random.default_rng(123)
    out = fit_and_test(
        lambda S, seed: S.sum() + rng.normal(),
        32,
        16,
        512,
        rng,
        ci=ci,
        ratio_ci=ratio_ci,
    )
    assert out["ci_hi"] >= out["ci_lo"] and out["r2_ci_lo"] <= out["r2_ci_hi"]
    out = fit_and_test(lambda S, seed: 2.0, 32, 16, 512, rng, ci=ci, ratio_ci=ratio_ci)
    assert out["r2_add_screened"] and out["p_value"] == 1
