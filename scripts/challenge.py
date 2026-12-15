"""Conditional power cross-check. Run python -m scripts.challenge from project root."""

from pathlib import Path
import hashlib, json, ctypes as ct, subprocess, time, itertools
import numpy as np
import pandas as pd
from scipy.stats import f, ncf, hypergeom

from src.spectral import select_optimal_scale

from math import prod
import yaml

cfg = yaml.safe_load(Path("configs/challenge.yaml").read_text())
N = cfg["n_designs"]
families = cfg["families"]
budgets = cfg["budgets"]
out = Path("results/conditional")
out.mkdir(exist_ok=True, parents=True)


def stream(task, i):
    h = hashlib.sha256(
        json.dumps(task, sort_keys=True, separators=(",", ":")).encode()
    ).digest()
    return np.random.default_rng(
        np.random.SeedSequence([cfg["master_seed"], int.from_bytes(h[:4], "little"), i])
    )


def compile_kernel():
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            "scripts/cube_kernel.cpp",
            "-o",
            "results/conditional/cube_kernel.so",
        ],
        check=True,
    )
    fun = ct.CDLL("results/conditional/cube_kernel.so").project
    fun.argtypes = [ct.c_int] * 4 + [
        np.ctypeslib.ndpointer(np.int16, 2, None, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS"),
        ct.c_int,
        np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
    ]
    fun.restype = None
    return fun


def design(name, d, k):
    s = select_optimal_scale(d, k)[0]
    sizes = {
        "Opt": 2 * s,
        "Balanced": round(4 * k * (1 - k / d) / 3),
        "SingleSwap": 2,
        "SeedContrast": 2 * (k // 4),
        "CompHalf": 2 * (k // 2),
    }
    if name in ("Split", "Thirds", "Resample"):
        w = {"Split": [0, 1], "Thirds": [0, 1, 2], "Resample": [0, 1, 2, 2]}[name]
        return 2, None, np.array(w, dtype=np.int8)
    q = int(name[-1]) if name.startswith("Cube") else 2
    moves = sizes.get(name, k)
    size = moves // q + (np.arange(q) < moves % q).astype(int)
    return q, np.repeat(np.arange(q + 1, dtype=np.int8), [*size, k - moves]), None


def scales(d, k):
    def variance(j):
        return 2**j * prod(
            (k - i) * (d - k - i) / ((d - 2 * i) * (d - 2 * i - 1)) for i in range(j)
        )

    t = np.arange(9)
    w = hypergeom.pmf(t, d, k, 8)
    g = (t >= 4).astype(float)
    a = t - t @ w
    V = (g * g) @ w - (g @ w) ** 2 - ((a * g) @ w) ** 2 / ((a * a) @ w)
    return cfg["r_star"] / np.array(
        [variance(2) * (d // 4), variance(2) * 10, variance(3) * (d // 6), V]
    )


def run(name, d, k, kernel, check=False):
    q, groups, law = design(name, d, k)
    V = 2**q
    assert 40 <= d <= 1024 and 0 < k <= d // 2 and 2 <= q <= 6
    m = max(budgets) // (V * 2)
    E = np.empty((N, m, 4))
    # Each trial stream supplies independent permutations and any random sizes.
    for lo in range(0, N, 20):
        n = min(N - lo, 20)
        p = np.empty((n, m, d), np.int16)
        g = groups if law is None else np.empty((n, m, k), np.int8)
        for j in range(n):
            rng = stream(dict(stage="condition", design=name, d=d, k=k), lo + j)
            p[j] = np.arange(d)
            rng.permuted(p[j], axis=1, out=p[j])
            if law is not None:
                g[j] = rng.choice(law, (m, k))
        kernel(
            n * m, d, k, q, p.reshape(-1, d), g, int(law is not None), E[lo : lo + n]
        )
        if check and lo == 0:
            from src.dgps import make_dgp

            v = np.arange(V)
            b = (v[:, None] >> np.arange(q)) & 1
            C = np.linalg.qr(np.c_[np.ones(V), b], mode="complete")[0][:, q + 1 :]
            for j, family in enumerate(families):
                model = make_dgp(5, d, k, family=family)
                for i in range(4):
                    y = np.zeros((V, d), int)
                    y[:, k : 2 * k] = (
                        v[:, None] >> (g if law is None else g[0, i])
                    ) & 1
                    y[:, :k] = 1 - y[:, k : 2 * k]
                    x = y[:, p[0, i]]
                    assert np.all(x.sum(1) == k)
                    actual = (model.batch(x) @ C) ** 2
                    assert abs(actual.sum() - E[0, i, j] * scales(d, k)[j]) < 1e-9
    assert E.min() >= 0
    return E * scales(d, k), V, V - q - 1


def power(energy, V, rank, R, sigma, m):
    # Exact independent Gaussian numerator and within-vertex pure error.
    a = m * rank
    b = m * V * (R - 1)
    z = f.isf(0.05, a, b)
    nc = R * energy[:, m - 1, :] / sigma
    ans = 1 - ncf.cdf(z, a, b, nc)  # Use cdf for nc=0, lower bound on power is .05.
    assert (
        np.isfinite(ans).all() and np.min(ans) > 0.049999 and np.max(ans) <= 1.0000001
    )
    return ans


def study(d, k, name, kernel):
    path = out / f"{d}_{k}_{name}.csv"
    if path.exists():
        return
    E, V, rank = run(name, d, k, kernel, check=True)
    # Each row in the archive is one simulation trial. Reused across noise
    # and budget settings. The U-stat numerator signal is the sum across blocks.
    np.save(out / f"{d}_{k}_{name}.npy", E.astype(np.float32))
    cum = E.cumsum(axis=1)
    rows = []
    for B, R, sig in itertools.product(budgets, cfg["fixed_R"], cfg["sigma2"]):
        m = B // (V * R)
        if not m:
            continue
        prob = power(cum, V, rank, R, sig, m)
        for j, family in enumerate(families):
            p = prob[:, j].mean()
            se = prob[:, j].std(ddof=1) / np.sqrt(N)
            rows.append(
                (
                    d,
                    k,
                    name,
                    V,
                    rank,
                    B,
                    R,
                    m,
                    m * V * R,
                    sig,
                    family,
                    p,
                    se,
                    max(0, p - 1.96 * se),
                    min(1, p + 1.96 * se),
                    E[:, :, j].mean(),
                )
            )
    pd.DataFrame(
        rows,
        columns="d k method vertices rank budget R blocks calls sigma2 family power se low high mean_energy".split(),
    ).to_csv(path, index=False)


if __name__ == "__main__":
    start = time.time()
    kernel = compile_kernel()
    for d in [128, 1024, 64]:
        for k in [d // 2, d // 4]:
            for name in [
                "Opt",
                "Thirds",
                "Resample",
                "Balanced",
                "Cube3",
                "Cube4",
                "Cube5",
                "Cube6",
                "SingleSwap",
                "SeedContrast",
                "CompHalf",
            ] + (["Split"] if 4 * k == d else []):
                study(d, k, name, kernel)
                print(d, k, name, round(time.time() - start, 2), flush=True)
    df = pd.concat([pd.read_csv(f) for f in sorted(out.glob("*.csv"))])
    df.to_csv("results/conditional_power.csv", index=False)
