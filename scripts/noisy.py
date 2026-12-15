"""Realized-noise G3 experiments, python -m scripts.noisy from repository root."""

import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binom, f, t

from src.dgps import make_dgp
from src.estimators import _design, _u
from src.runner import _rss, task_hash
from src.spectral import _mu, select_optimal_scale

CFG = yaml.safe_load(Path("configs/sim_prereg.yaml").read_text())
N = CFG["rep_id_stop_exclusive"]
SEED = CFG["master_seed"]
BUDGETS = CFG["budgets"]
D, K = 128, 64
S = select_optimal_scale(D, K)[0]
SCALES = {
    "OptContrast": S,
    "Thirds": 0,
    "SeedContrast": 16,
    "SingleSwap": 1,
    "CompHalf": 32,
    "WalshCube": 21,
    "Unreplicated": S,
    "Adaptive": S,
}
OUT = Path("results")
SHARDS = OUT / "sim_main.parquet"


@lru_cache(None)
def design(method):
    if method != "Thirds":
        return _design(D, K, 3 if method == "WalshCube" else 2, SCALES[method])
    # One direction has Bin(k,1/3) swaps. Both combined have Bin(k,2/3).
    j = np.arange(K + 1)
    mu = np.stack([_mu(D, K, i, K) for i in range(K + 1)])
    eig = 4 + (4 * binom.pmf(j, K, 2 / 3) - 8 * binom.pmf(j, K, 1 / 3)) @ mu
    eig[:2] = 0
    return _design(D, K, 2, S)[0], eig


def masks(gen, m, method, rho):
    """Independent uniform permutations encode the position of each input."""
    if rho:
        radii = np.rint(32 * (1 - np.array([0, rho, 2 * rho]))).astype(int)
        p = np.broadcast_to(np.arange(D, dtype=np.int16), (m, 3, D))
        p = gen.permuted(p, axis=-1)
        x = np.empty((m, 6, D), np.int8)
        x[:, ::2] = p < K
        x[:, 1::2] = (p >= radii[:, None]) & (p < radii[:, None] + K)
        return x
    p = gen.permuted(np.broadcast_to(np.arange(D, dtype=np.int16), (m, D)), axis=-1)
    v = 8 if method == "WalshCube" else 4
    if method == "Thirds":
        labels = gen.integers(3, size=(m, K), dtype=np.int8)
        g = np.take_along_axis(labels, p % K, axis=1)
    else:
        g = (p % K) // SCALES[method]
    flipped = (np.arange(v, dtype=np.int8)[:, None] >> g[:, None, :]) & 1
    return flipped ^ (p[:, None, :] < K)


def draw(gens, m, r, model, method, rho=0.0):
    v = 6 if rho else (8 if method == "WalshCube" else 4)
    y = np.empty((len(gens), m, v, r))
    for i in range(0, len(gens), 20):
        group = gens[i : i + 20]
        x = np.stack([masks(g, m, method, rho) for g in group])
        signal = model.batch(x)
        z = np.stack(
            [
                g.standard_t(4, (m, v, r)) / np.sqrt(2)
                if model.noise == "t4"
                else g.standard_normal((m, v, r))
                for g in group
            ]
        )
        y[i : i + 20] = (
            signal[..., None] + np.sqrt(model.noise_variance(x))[..., None] * z
        )
    return y


def variance(y):
    m = y.shape[1]
    z = y - y.mean((1, 2, 3), keepdims=True)
    a = _u(z).mean(2)
    b2 = z.mean((2, 3)) ** 2
    pseudo = a + (2 * b2 - b2.sum(1, keepdims=True) / (m - 1)) / (m - 2)
    return pseudo.mean(1), pseudo, y.var(-1, ddof=1).mean((1, 2))


def analyze(y, method, rho=0.0, sign_gens=None):
    n, m, v, r = y.shape
    crit = t.ppf(0.975, m - 1)
    if r == 1:
        q = (design(method)[0] @ y).reshape(n, m) ** 2
        eig = design(method)[1][2:]
        return {
            "r_star_hat": q.mean(1) * 2 / (eig.min() + eig.max()),
            "status": "biased_control",
        }
    var, pseudo, sig = variance(y)
    if rho:
        grid = np.array([0, rho, 2 * rho])
        weights = np.linalg.solve(
            np.vstack([np.ones(3), grid, grid**2]), [0.0, 1.0, 0.0]
        )
        a = y.mean(-1)
        a -= a.mean(1, keepdims=True)
        cross = a[:, :, ::2] * a[:, :, 1::2]
        q = (
            pseudo
            - ((m * cross - cross.sum(1, keepdims=True) / (m - 1)) / (m - 2)) @ weights
        )
        mu = q.mean(1)
        se = q.std(1, ddof=1) / np.sqrt(m)
        return {
            "r_star_hat": mu,
            "var_f_hat": var,
            "sigma2_hat": sig,
            "ci_lo": mu - crit * se,
            "ci_hi": mu + crit * se,
            "p_value": t.sf(mu / se, m - 1),
            "status": "approx_stability",
        }
    C, eig = design(method)
    z = C @ y
    q = _u(z).sum(2)
    mu = q.mean(1)
    if np.all(y == y[..., :1]):
        tol = 1e-11 * np.max(np.abs(y), axis=(1, 2, 3)) * np.abs(C).sum(1).max()
        p = (np.max(np.abs(z), axis=(1, 2, 3)) <= tol).astype(float)
    elif sign_gens is None:
        df = m * len(C)
        numerator = r * (z.mean(-1) ** 2).sum((1, 2)) / ((C[0] @ C[0]) * df)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(
                sig > 0, f.sf(numerator / sig, df, m * v * (r - 1)), numerator < 1e-22
            )
    else:
        score = (z[..., : r // 2].mean(-1) * z[..., r // 2 :].mean(-1)).sum(2)
        p = np.array(
            [
                (1 + np.sum(g.integers(2, size=(999, m), dtype=np.int8) @ s <= 0))
                / 1000
                for g, s in zip(sign_gens, score)
            ]
        )
    lo, hi = min(eig[2:]), max(eig[2:])
    blind = lo <= 1e-14
    scale = eig[2] if blind else (lo + hi) / 2
    x = q.var(1, ddof=1) / m
    h = crit * np.sqrt(x)
    out = {
        "r_star_hat": mu / scale,
        "q_hat": mu,
        "var_f_hat": var,
        "sigma2_hat": sig,
        "ci_lo": (mu - h) / hi,
        "ci_hi": np.inf if blind else np.maximum(0, mu + h) / lo,
        "r_star_lo": mu / hi if blind else np.minimum(mu / hi, mu / lo),
        "r_star_hi": np.inf if blind else np.maximum(mu / hi, mu / lo),
        "p_value": p,
        "status": "blind" if blind else "ok",
    }
    if blind:
        return out
    xy = ((q - mu[:, None]) * (pseudo - var[:, None])).sum(1) / (m * (m - 1))
    yy = pseudo.var(1, ddof=1) / m
    keep = var > 2 * np.sqrt(yy)
    A, B, H = var**2 - crit**2 * yy, mu * var - crit**2 * xy, mu**2 - crit**2 * x
    gap = np.sqrt(np.maximum(0, B**2 - A * H))
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.where(A > 0, (B - gap) / A, -np.inf)
        U = np.where(A > 0, (B + gap) / A, np.inf)
        out.update(
            r2_add_hat=np.where(keep, 1 - mu / (scale * var), np.nan),
            r2_ci_lo=np.where(keep, 1 - np.maximum(U / lo, U / hi), np.nan),
            r2_ci_hi=np.where(keep, 1 - np.minimum(L / lo, L / hi), np.nan),
        )
    return out


def jobs():
    core = [{"scenario": 3}] + [
        {"scenario": 9 if f == "threshold" else 5, "family": f}
        for f in ["diffuse2", "sparse2", "cubic", "threshold"]
    ]
    for name in [
        "OptContrast",
        "Thirds",
        "Adaptive",
        "SeedContrast",
        "SingleSwap",
        "CompHalf",
        "WalshCube",
        "Unreplicated",
    ]:
        for spec in core:
            yield spec, name, 0.0
    for rho in [0.125, 0.25, 0.0625, 0.1875, 0.375]:
        for spec in core:
            yield spec, "Saunshi23" if rho == 0.125 else "SaunshiTuned", rho
    for name in ["OptContrast", "Thirds"]:
        for noise in ["hetero", "t4"]:
            for fraction in [0.0, 0.1]:
                yield {"scenario": 7, "noise": noise, "fraction": fraction}, name, 0.0
        for v in [0.02, 1.0]:
            yield {"scenario": 8, "variance": v}, name, 0.0
    for name in ["OptContrast", "Adaptive", "Thirds"]:
        for sig in [0.05, 0.25, 0.5]:
            for frac in [0.05, 0.1, 0.25]:
                if (sig, frac) != (0.25, 0.1):
                    yield {"scenario": 2, "sigma2": sig, "fraction": frac}, name, 0.0
    for name in ["OptContrast", "Thirds"]:
        for v, s in [(5, "dense"), (1, 5), (5, 5)]:
            yield {"scenario": 3, "variance": v, "sparsity": s}, name, 0.0
        for family in ["diffuse2", "cubic", "mixed"]:
            yield {"scenario": 1, "family": family}, name, 0.0
        for family in ["and", "or", "neural"]:
            yield {"scenario": 9, "family": family}, name, 0.0


def shard(spec, method, rho):
    stream = task_hash({"stage": "noisy", "model": spec, "method": method, "rho": rho})
    dest = SHARDS / f"{stream:08x}.parquet"
    if dest.exists():
        return dest
    start = time.perf_counter()
    model = make_dgp(**spec)
    gens = [
        np.random.default_rng(np.random.SeedSequence([SEED, stream, i]))
        for i in range(N)
    ]
    v = 6 if rho else (8 if method == "WalshCube" else 4)
    rows = []

    def collect(y, B, ids, pilot=0):
        n, m, _, r = y.shape
        calls = pilot + m * v * r
        assert calls <= B and n == len(ids)
        sign = [gens[i] for i in ids] if model.noise != "gaussian" else None
        row = pd.DataFrame(
            dict(
                dgp_or_task=str(model.scenario),
                family=model.family,
                fraction=model.fraction,
                variance=float(model.variance),
                noise=model.noise,
                sigma2=model.sigma2,
                sparsity=str(spec.get("sparsity", "dense")),
                d=D,
                k=K,
                p=0.5,
                budget_B=B,
                method=method,
                s=SCALES.get(method, 0),
                rho=rho,
                R=r,
                M=m,
                oracle_calls=calls,
                pilot_calls=pilot,
                seed=SEED,
                task_hash=stream,
                rep_id=ids,
                r_star_true=model.R_star,
                **analyze(y, method, rho, sign),
            )
        )
        row["run_id"] = [f"{stream:08x}-{B}-{r}-{j}" for j in ids]
        rows.append(row)

    ids = np.arange(N)
    if method == "Adaptive":
        for B in BUDGETS:
            m0 = int(0.15 * B) // 8
            if B - 8 * m0 < 128:
                m0 = 0
                R = np.full(N, 2)
            else:
                pilot = draw(gens, m0, 2, model, method)
                q = _u(design(method)[0] @ pilot).reshape(N, m0)
                sig = pilot.var(-1, ddof=1).mean((1, 2))
                var0 = q.var(1, ddof=1) - 8 * sig * q.mean(1) - 16 * sig**2
                R = np.clip(
                    np.rint(1 + np.sqrt(32 * sig**2 / np.maximum(var0, 1e-12))),
                    2,
                    (B - 8 * m0) // 64,
                ).astype(int)
            for r in np.unique(R):
                ix = ids[R == r]
                m = (B - 8 * m0) // (4 * r)
                collect(draw([gens[j] for j in ix], m, r, model, method), B, ix, 8 * m0)
    else:
        for r in [2] if rho else [1] if method == "Unreplicated" else [2, 4, 6]:
            y = draw(gens, max(BUDGETS) // (v * r), r, model, method, rho)
            for B in BUDGETS:
                m = B // (v * r)
                if m >= 3:
                    collect(y[:, :m], B, ids)
    df = pd.concat(rows, ignore_index=True)
    for col in [
        "q_hat",
        "p_value",
        "ci_lo",
        "ci_hi",
        "var_f_hat",
        "sigma2_hat",
        "r_star_lo",
        "r_star_hi",
        "r2_add_hat",
        "r2_ci_lo",
        "r2_ci_hi",
    ]:
        if col not in df:
            df[col] = np.nan
    df["reject_05"] = (df.p_value <= 0.05).astype("boolean").mask(df.p_value.isna())
    df["r2_add_screened"] = df.r2_add_hat.isna()
    df["wall_sec"] = (time.perf_counter() - start) / len(df)
    df["peak_mb"] = _rss()
    assert df.r_star_hat.notna().all() and df.run_id.is_unique
    assert method == "Unreplicated" or df.p_value.between(0, 1).all()
    df[sorted(df.columns)].to_parquet(
        dest.with_suffix(".tmp"), index=False, compression="zstd"
    )
    dest.with_suffix(".tmp").replace(dest)
    print(dest, method, spec, round(time.perf_counter() - start, 2), _rss(), flush=True)
    return dest


def generate():
    SHARDS.mkdir(parents=True, exist_ok=True)
    return [shard(*job) for job in jobs()]


def summarize(df):
    keys = [
        "dgp_or_task",
        "family",
        "variance",
        "fraction",
        "noise",
        "sigma2",
        "sparsity",
        "d",
        "k",
        "p",
        "method",
        "rho",
        "s",
        "status",
        "task_hash",
    ]
    row = {key: df[key].iloc[0] for key in keys}
    records = []
    R = df.R if row["method"] != "Adaptive" else 0 * df.R
    for (B, r), z in df.groupby([df.budget_B, R]):
        assert len(z) == N and z.rep_id.nunique() == N
        truth = z.r_star_true.iloc[0]
        errors = z.r_star_hat.to_numpy() - truth
        mse = np.mean(errors**2)
        relse = np.std(errors**2, ddof=1) / (2 * np.sqrt(N) * mse) if mse else 0
        h = 1.95996398454
        p = float(z.reject_05.mean()) if z.p_value.notna().all() else np.nan
        a = (p + h * h / (2 * N)) / (1 + h * h / N)
        b = h * np.sqrt(p * (1 - p) / N + h * h / (4 * N**2)) / (1 + h * h / N)
        ratio = z.loc[~z.r2_add_screened]
        r2 = 1 - row["fraction"]
        rx = ratio.r2_add_hat - r2
        cover = (z.ci_lo <= truth) & (z.ci_hi >= truth)
        records.append(
            dict(
                **row,
                budget_B=B,
                R=r,
                N=N,
                avg_R=z.R.mean(),
                avg_calls=z.oracle_calls.mean(),
                power=p,
                power_lo=a - b,
                power_hi=a + b,
                r_star_true=truth,
                bias=errors.mean(),
                bias_se=errors.std(ddof=1) / np.sqrt(N),
                rel_bias=errors.mean() / truth if truth else np.nan,
                rmse=np.sqrt(mse),
                rmse_relative_se=relse,
                precision_flag=relse > 0.05 or row["noise"] == "t4",
                negative_rate=(z.r_star_hat < 0).mean(),
                coverage=cover.mean() if z.ci_lo.notna().all() else np.nan,
                ratio_n=len(ratio),
                screen_rate=1 - len(ratio) / N,
                ratio_coverage=((ratio.r2_ci_lo <= r2) & (ratio.r2_ci_hi >= r2)).mean(),
                ratio_unbounded=np.isinf(ratio.r2_ci_hi).mean(),
                ratio_bias=rx.mean(),
                ratio_rmse=np.sqrt((rx**2).mean()),
                avg_sigma2=z.sigma2_hat.mean(),
                avg_var_f=z.var_f_hat.mean(),
                wall_sec=z.wall_sec.sum(),
                peak_mb=z.peak_mb.max(),
            )
        )
    return records


def write_summary(paths, dest=OUT / "sim_summary_main.csv"):
    assert len(paths) == len(set(paths))
    records = []
    for path in paths:
        records.extend(summarize(pd.read_parquet(path)))
    df = pd.DataFrame(records)
    print(len(df), "cells", df.N.sum(), "rows")
    df.to_csv(dest, index=False, float_format="%.10g")
    return df


if __name__ == "__main__":
    paths = generate()
    assert set(paths) == set(SHARDS.glob("*.parquet")), "unexpected shards"
    write_summary(paths)
