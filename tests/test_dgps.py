"""Population and empirical calibration checks for the Section 8.2 ladder."""

from itertools import combinations

import numpy as np
import pytest

from src.dgps import make_dgp


@pytest.fixture(scope="module")
def small():
    indices = np.array(list(combinations(range(16), 8)))
    masks = np.zeros((len(indices), 16))
    np.put_along_axis(masks, indices, 1, axis=1)
    return masks


@pytest.mark.parametrize(
    "scenario,family",
    [
        (1, "mixed"),
        (2, "cubic"),
        (3, None),
        (4, None),
        (5, "diffuse2"),
        (6, "cubic"),
        (7, None),
        (8, "single2"),
        (9, "threshold"),
        (9, "neural"),
        (9, "and"),
        (9, "or"),
        (10, "diffuse2"),
    ],
)
def test_population(small, scenario, family):
    model = make_dgp(scenario, 16, family=family)
    a, g = model.components(small)
    f = model.batch(small)
    assert abs(f.mean() - model.mean) < 1e-12
    assert abs(g.mean()) < 1e-12
    assert np.max(np.abs(g @ small / len(g))) < 1e-12
    assert a.var() == pytest.approx(model.W1)
    assert g.var() / f.var() == pytest.approx(model.fraction, abs=1e-12)
    assert sum(w for j, w in model.spectrum.items() if j >= 2) == pytest.approx(g.var())
    assert model.noise_variance(small).mean() == pytest.approx(model.sigma2)
    if scenario == 7:
        v = model.noise_variance(small)
        assert (v.min(), v.max()) == pytest.approx((0.1, 0.4))
        assert np.cov(v, f)[0, 1] > 0
    if family == "threshold":
        assert sum(w for j, w in model.spectrum.items() if j >= 4) > 0


@pytest.mark.parametrize("scenario", range(1, 11))
def test_empirical_linear_leakage(scenario):
    # A small slice keeps the OLS noise floor (d-1)/50000 below 1e-3.
    d = 32 if scenario == 4 else 16
    model = make_dgp(scenario, d)
    rng = np.random.default_rng(20260419)
    x = (rng.random((50000, d)).argsort(axis=1) < d // 2).astype(float)
    a, g = model.components(x)
    assert abs(g.var() / (a + g).var() - model.fraction) <= 0.005
    if model.R_star:
        proj = x @ np.linalg.lstsq(x, g, rcond=None)[0]
        assert np.mean(proj**2) / g.var() < 0.001


@pytest.mark.parametrize("family", ["diffuse2", "sparse2", "cubic", "threshold"])
def test_core(family):
    model = make_dgp(9 if family == "threshold" else 5, 128, family=family)
    rng = np.random.default_rng(20260419)
    # Independent batches avoid allocation of a 100000 x d design.
    samples = []
    for _ in range(100):
        keys = rng.random((1000, 128))
        x = keys < np.partition(keys, 64, axis=1)[:, 64, None]
        samples.append(model.components(x))
    a, g = np.concatenate(samples, axis=1)
    assert abs(g.var() / (a + g).var() - 0.1) < 0.0015
    assert abs((a + g).var() - 1) < 0.015


def test_variants():
    for d in (128, 1024, 10000, 50000):
        model = make_dgp(10, d, k=d // 4)
        assert np.isfinite(model(np.arange(d // 4), 10))
    for scenario, variance in [(3, 5), (4, 1)]:
        model = make_dgp(scenario, 256, sparse=True, variance=variance)
        assert np.count_nonzero(model.b) == 5
        assert model.W1 == pytest.approx(model.b @ model.b * 64 / 255)
    model = make_dgp(7, noise="t4")
    S = np.arange(64)
    assert model(S, 9) == model(S, 9) != model(S, 10)
    assert make_dgp(8).variance == 0.02


def test_crossover_sparsity():
    assert np.count_nonzero(make_dgp(6, 32, sparsity=20).b) == 20
    with pytest.raises(ValueError):
        make_dgp(6, 16, sparsity=20)
