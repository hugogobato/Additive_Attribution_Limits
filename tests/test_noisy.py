"""Vectorization should preserve the reference analysis on identical data."""

import numpy as np

from scripts.noisy import SCALES, analyze, design, masks
from src.estimators import _stability, analyze_blocks


def test_batch():
    g = np.random.default_rng(123)
    for name in SCALES:
        if name == "Unreplicated":
            continue
        x = masks(g, 20, name, 0.0)
        assert np.all(x.sum(-1) == 64)
        C, eig = design(name)
        assert np.max(np.abs(C @ x)) < 1e-10
        y = g.normal(size=(3, 20, x.shape[1], 4))
        y[..., 0:] += g.normal(size=y.shape[:-1])[..., None]
        for sign in [False, True]:
            out = analyze(
                y,
                name,
                sign_gens=[np.random.default_rng(i) for i in range(3)]
                if sign
                else None,
            )
            for i, block in enumerate(y):
                ref = analyze_blocks(
                    block,
                    C,
                    eig,
                    np.random.default_rng(i),
                    "sign" if sign else "gaussian",
                )
                for field, a in out.items():
                    if field == "status" or ref[field] is None:
                        continue
                    np.testing.assert_allclose(
                        np.broadcast_to(a, 3)[i], ref[field], atol=1e-10
                    )


def test_stability():
    g = np.random.default_rng(12)
    y = g.normal(size=(3, 20, 6, 2))
    for rho in [0.0625, 0.125, 0.1875, 0.25, 0.375]:
        out = analyze(y, "SaunshiTuned", rho)
        for i, block in enumerate(y):
            pairs = iter(block.reshape(-1, 2))
            ref = _stability(lambda s, r, it=pairs: next(it), g, 128, 64, 240, rho)
            for field, a in out.items():
                if field != "status":
                    np.testing.assert_allclose(a[i], ref[field], atol=1e-10)


def test_thirds_calibration():
    # For group counts X,Y the degree-two weight is proportional to XY.
    # Over iid labels E(XY)=k(k-1)/9. This checks diagonal vs adjacent distances.
    from src.spectral import contrast_eigenvalues

    eig = design("Thirds")[1]
    expected = contrast_eigenvalues(128, 64, 1)[2] * 64 * 63 / 9
    np.testing.assert_allclose(eig[2], expected, atol=1e-13)
    assert np.all(eig[2:] > 0)


def test_deterministic_cancellation():
    g = np.random.default_rng(13)
    x = masks(g, 5, "Thirds", 0.0)
    f = x @ g.standard_normal(128)
    y = np.repeat(f[None, ..., None], 6, axis=-1)
    assert analyze(y, "Thirds")["p_value"].item() == 1
