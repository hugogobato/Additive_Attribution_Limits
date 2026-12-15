from pathlib import Path
import numpy as np
import yaml
from src.estimators import fit_and_test


def test_protocol():
    c = yaml.safe_load(
        (Path(__file__).parents[1] / "configs" / "sim_prereg.yaml").read_text()
    )
    assert sorted(c["scenarios"]) == list(range(1, 11))
    assert (
        0.5 / np.sqrt(c["rep_id_stop_exclusive"]) <= c["precision"]["max_binomial_se"]
    )


def test_adaptive_cap():
    for B in (64, 128, 144, 256, 512, 1024):
        res = fit_and_test(
            lambda S, seed: float(seed % 2),
            32,
            16,
            B,
            np.random.default_rng(B),
            "Adaptive",
        )
        assert res["oracle_calls"] <= B
        if B < 128:
            assert res["status"] == "infeasible"
        else:
            assert res["M"] >= 16 and 2 <= res["R"] <= (B - res["pilot_calls"]) // 64
            assert res["r_star_lo"] <= res["r_star_hi"]
