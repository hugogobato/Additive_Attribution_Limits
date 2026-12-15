"""Gaussian oracle comparison using exact conditional power, plus held-out risk diagnostics."""

import time, resource
import numpy as np
import pandas as pd
from scipy.stats import ncf, f
from scipy.linalg import solve
from src.spectral import select_optimal_scale
from src.dgps import make_dgp
from scripts.challenge import stream, N
from src.estimators import fit_and_test


def summary(vals):
    return {
        key: fn(vals)
        for key, fn in [
            ("power", np.mean),
            ("se", lambda p: p.std(ddof=1) / np.sqrt(len(p))),
        ]
    }


def lof():
    # Conditional loss for the residual projection depends only on nonlinear
    # terms. Any additive coefficients (incl. 5/20-sparse and dense) cancel.
    out = []
    for d in [16, 32, 64, 128, 256]:
        start = time.time()
        model = make_dgp(6, d)
        ysq = np.zeros((N, 4))
        counts = np.zeros((N, 4))
        for rep in range(N):
            rng = stream(dict(stage="crossover", d=d), rep)
            x = rng.random((512, d))
            x = (x < np.partition(x, d // 2, axis=1)[:, d // 2, None]).astype(float)
            y = model.components(x)[1]
            for col, n in enumerate([64, 128, 256, 512]):
                if n <= d:
                    continue
                z = x[:n]
                try:
                    b = solve(z.T @ z, z.T @ y[:n], assume_a="pos", check_finite=False)
                    rank = d
                except np.linalg.LinAlgError:
                    b, _, rank, _ = np.linalg.lstsq(z, y[:n], rcond=None)
                ysq[rep, col] = np.sum((y[:n] - z @ b) ** 2)
                counts[rep, col] = n - rank
        for col, n in enumerate([64, 128, 256, 512]):
            if n <= d:
                continue
            df = counts[:, col]
            for sig in [0.05, 0.25, 0.5]:
                p = 1 - ncf.cdf(f.isf(0.05, df, n), df, n, 2 * ysq[:, col] / sig)
                out.append(
                    dict(
                        method="OLS-LOF",
                        d=d,
                        budget=2 * n,
                        sigma2=sig,
                        **summary(p),
                        conditional_mean=(ysq[:, col] / df).mean(),
                        nrep=N,
                    )
                )
        print("OLS", d, time.time() - start, flush=True)
        pd.DataFrame(out).to_csv("results/ols.csv", index=False)


def contrast():
    out = []
    for d in [16, 32, 64, 128, 256, 1024, 10000, 50000]:
        start = time.time()
        k = d // 2
        model = make_dgp(10, d)
        s, L, H, c, _ = select_optimal_scale(d, k)
        m = 32 if d >= 10000 else 64
        lookup = np.zeros((4, d), dtype=np.int8)
        for i in range(4):
            lookup[i, :k] = 1
            for bit in range(2):
                if i >> bit & 1:
                    lookup[i, bit * s : (bit + 1) * s] = 0
                    lookup[i, k + bit * s : k + (bit + 1) * s] = 1
        E = []
        for rep in range(N):
            rng = stream(dict(stage="scaling", d=d), rep)
            x = np.tile(np.arange(d, dtype=np.int32), (m, 1))
            rng.permuted(x, axis=1, out=x)
            signal = np.zeros(m)
            for j, sign in enumerate([1, -1, -1, 1]):
                z = lookup[j, x]
                a = z[:, ::2] - z[:, 1::2]
                signal += sign * (a[:, ::2] * a[:, 1::2]).sum(1)
            E.append((signal * model.terms[0][-1]) ** 2)
        for blocks in [32] if d >= 10000 else [8, 16, 32, 64]:
            ss = np.array(E)[:, :blocks].sum(1)
            for sig in [0.05, 0.25, 0.5]:
                p = 1 - ncf.cdf(
                    f.isf(0.05, blocks, 12 * blocks), blocks, 12 * blocks, ss / sig
                )
                out.append(
                    dict(
                        method="Opt-R4",
                        d=d,
                        budget=16 * blocks,
                        sigma2=sig,
                        **summary(p),
                        conditional_mean=ss.mean() / (blocks * c),
                        nrep=N,
                        elapsed=time.time() - start,
                        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        / 1024,
                    )
                )
        print("Scale", d, time.time() - start, flush=True)
        pd.DataFrame(out).to_csv("results/scaling.csv", index=False)


def risk():
    # Small risk-only supplement. Test of zero held-out prediction error is
    # invalid for additivity. Avoid using its rejection rate as power.
    records = []
    for d in [32, 256]:
        for frac in [0, 0.1]:
            model = make_dgp(4, d, fraction=frac)
            for method in ["Ridge", "Lasso"]:
                for i in range(100):
                    rng = stream(
                        dict(stage="risk", d=d, fraction=frac, method=method), i
                    )
                    res = fit_and_test(model, d, d // 2, 256, rng, method=method)
                    assert res["oracle_calls"] == 256
                    records.append(
                        (d, frac, method, i, res["r_star_hat"], res["penalty"])
                    )
                print("Risk", d, frac, method, flush=True)
                pd.DataFrame(
                    records, columns=["d", "truth", "method", "rep", "risk", "penalty"]
                ).to_csv("results/cv_risk.csv", index=False)


if __name__ == "__main__":
    lof()
    contrast()
    df = pd.concat(
        [pd.read_csv("results/" + name + ".csv") for name in ["scaling", "ols"]]
    )
    df.to_parquet("results/sim_crossover.parquet", index=False)
    risk()
