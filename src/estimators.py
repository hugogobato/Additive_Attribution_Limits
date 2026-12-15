"""Equal-budget slice estimators. An oracle accepts integer indices and an integer seed."""

from functools import lru_cache
from itertools import product
import numpy as np
from scipy.stats import f, t
from .spectral import contrast_eigenvalues, select_optimal_scale, walsh_cube_eigenvalues

METHODS = (
    "OptContrast",
    "Adaptive",
    "SeedContrast",
    "SingleSwap",
    "CompHalf",
    "WalshCube",
    "Saunshi23",
    "SaunshiTuned",
    "OLS-LOF",
    "Ridge",
    "Lasso",
    "Unreplicated",
)
NAN = float("nan")


def _u(x):
    return x.mean(-1) ** 2 - x.var(-1, ddof=1) / x.shape[-1]


def _se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def _variance(y):
    # Jackknife pseudovalues for the unbiased systematic variance.
    m = len(y)
    z = y - y.mean()
    a = _u(z).mean(1)
    b = z.mean((1, 2))
    ss = b @ b
    v = a.mean() + ss / (m * (m - 1))
    return v, a + (2 * b * b - ss / (m - 1)) / (m - 2), y.var(-1, ddof=1).mean()


def _mean_ci(x, rng, ci, n_boot):
    n = len(x)
    mu = x.mean()
    se = _se(x)
    if ci == "t" or se == 0:
        h = t.ppf(0.975, n - 1) * se
        return mu - h, mu + h
    if ci == "bca":
        from scipy.stats import bootstrap

        return tuple(
            bootstrap(
                (x,),
                np.mean,
                method="BCa",
                random_state=rng,
                n_resamples=n_boot,
                batch=128,
            ).confidence_interval
        )
    if ci != "percentile-t":
        raise ValueError(ci)
    z = rng.choice(x, (n_boot, n))
    sd = z.std(1, ddof=1) / np.sqrt(n)
    if np.count_nonzero(sd) < 0.95 * n_boot:
        return NAN, NAN
    zz = (z.mean(1) - mu)[sd > 0] / sd[sd > 0]
    return tuple(mu - se * np.quantile(zz, [0.975, 0.025]))


def _ratio(q, v, pseudo, lo, hi, ratio_ci):
    m = len(q)
    if v <= 2 * _se(pseudo) or lo <= 0:
        return dict(r2_add_screened=True, r2_add_hat=None, r2_ci_lo=None, r2_ci_hi=None)
    a = q.mean()
    x, xy, _, y = (np.cov(q, pseudo) / m).ravel()
    c = t.ppf(0.975, m - 1) ** 2
    if ratio_ci == "delta":
        h = np.sqrt(max(0, c * (x - 2 * a / v * xy + (a / v) ** 2 * y))) / v
        L, H = a / v - h, a / v + h
    elif ratio_ci == "fieller":
        A, B, C = v * v - c * y, a * v - c * xy, a * a - c * x
        if A <= 0:
            L, H = -np.inf, np.inf
        else:
            h = np.sqrt(max(0, B * B - A * C))
            L, H = (B - h) / A, (B + h) / A
    else:
        raise ValueError(ratio_ci)
    return dict(
        r2_add_hat=1 - 2 * a / ((lo + hi) * v),
        r2_add_screened=False,
        r2_ci_lo=1 - max(H / lo, H / hi),
        r2_ci_hi=1 - min(L / lo, L / hi),
    )


def _sign(z, rng, n):
    # Split independent replicates, then flip one entire vector per block.
    r = z.shape[-1] // 2
    score = (z[..., :r].mean(-1) * z[..., r:].mean(-1)).sum(1)
    if not np.any(score):
        return 1.0
    count = 1
    for start in range(0, n, 256):
        flips = rng.integers(2, size=(min(n - start, 256), len(score)), dtype=np.int8)
        count += np.count_nonzero(flips @ score <= 0)
    return count / (n + 1)


def _ftest(ss1, df1, ss2, df2):
    if ss2 == 0:
        return float(ss1 == 0)
    return f.sf((ss1 / df1) / (ss2 / df2), df1, df2)


def analyze_blocks(
    y,
    C,
    eig,
    rng,
    noise_test="gaussian",
    ci="t",
    n_boot=1999,
    ratio_ci="fieller",
    n_sign=999,
):
    """y[M,vertices,R], C[rank,vertices] orthogonal equal norm, eig includes 0,1."""
    y, C = np.asarray(y, float), np.asarray(C, float)
    m, v, r = y.shape
    if m < 3 or r < 2:
        raise ValueError("need >=3 blocks and >=2 replicates")
    norm = C[0] @ C[0]
    if not np.allclose(C @ C.T, norm * np.eye(len(C))) or norm == 0:
        raise ValueError("rows must be orthogonal and of common nonzero length")
    z = C @ y
    # Guard cancellation in oracle sums under a deterministic additive null.
    deterministic = np.all(y == y[..., :1])
    tol = 1e-11 * np.max(np.abs(y)) * np.max(np.abs(C).sum(1))
    if deterministic and np.max(np.abs(z)) <= tol:
        z.fill(0)
    q = _u(z).sum(1)
    var, pseudo, sig = _variance(y)
    if noise_test == "gaussian":
        p = _ftest(
            r * np.sum(z.mean(-1) ** 2) / norm,
            m * len(C),
            0.0 if deterministic else sig * m * v * (r - 1),
            m * v * (r - 1),
        )
    elif noise_test == "sign":
        p = _sign(z, rng, n_sign)
    else:
        raise ValueError(noise_test)
    l, h = _mean_ci(q, rng, ci, n_boot)
    lo, hi = min(eig[2:]), max(eig[2:])
    blind = lo <= 1e-14
    scale = eig[2] if blind else (lo + hi) / 2
    return dict(
        M=m,
        R=r,
        q_hat=q.mean(),
        q_se=_se(q),
        sigma2_hat=sig,
        var_f_hat=var,
        var_f_se=_se(pseudo),
        r_star_hat=q.mean() / scale,
        r_star_lo=q.mean() / hi if blind else min(q.mean() / hi, q.mean() / lo),
        r_star_hi=np.inf if blind else max(q.mean() / hi, q.mean() / lo),
        ci_lo=l / hi,
        ci_hi=np.inf if blind else max(0.0, h) / lo,
        p_value=p,
        reject_05=bool(p <= 0.05),
        status="blind" if blind else "ok",
        **_ratio(q, var, pseudo, 0 if blind else lo, hi, ratio_ci),
    )


def _vertices(x, k, s, b):
    return [
        np.concatenate(
            [x[b * s : k]]
            + [x[a * k + i * s : a * k + (i + 1) * s] for i, a in enumerate(bits)]
        )
        for bits in product(range(2), repeat=b)
    ]


@lru_cache(None)
def _design(d, k, b, s):
    if b == 2:
        return np.array([[1, -1, -1, 1]]), contrast_eigenvalues(d, k, s)
    bits = np.array(list(product(range(2), repeat=b)))
    return (-1.0) ** (bits[bits.sum(1) >= 2] @ bits.T) / np.sqrt(
        8
    ), walsh_cube_eigenvalues(d, k, s)


def _stability(draw, rng, d, k, B, rho):
    # One superblock has three independent pairs, each endpoint replicated twice.
    m = B // 12
    radius = k * (d - k) / d
    distances = np.rint(radius * (1 - np.array([0, rho, 2 * rho]))).astype(int)
    if len(set(distances)) < 3 or min(distances) < 1 or m < 3:
        return dict(status="infeasible")
    grid = 1 - distances / radius
    weights = np.linalg.solve(np.vstack([np.ones(3), grid, grid**2]), [0.0, 1.0, 0.0])
    y = np.empty((m, 6, 2))
    for i in range(m):
        for j, r in enumerate(distances):
            x = rng.permutation(d)
            y[i, 2 * j] = draw(x[:k], 2)
            y[i, 2 * j + 1] = draw(x[r : r + k], 2)
    v, pseudo, sig = _variance(y)
    a = y.mean(2)
    a -= a.mean(0)
    cross = a[:, ::2] * a[:, 1::2]
    # Delete-one pseudovalues for paired sample covariance.
    cp = (m * cross - cross.sum(0) / (m - 1)) / (m - 2)
    q = pseudo - cp @ weights
    return dict(
        **_approx(q),
        M=m,
        R=2,
        var_f_hat=v,
        sigma2_hat=sig,
        rho=rho,
        status="approx_stability",
    )


def _approx(q):
    se = _se(q)
    p = t.sf(q.mean() / se, len(q) - 1) if se else float(q.mean() <= 0)
    h = t.ppf(0.975, len(q) - 1) * se
    return dict(r_star_hat=q.mean(), ci_lo=q.mean() - h, ci_hi=q.mean() + h, p_value=p)


def _regression(draw, rng, d, k, B, method):
    n = B // 2
    if n < 10 or (method == "OLS-LOF" and n <= d):
        return dict(status="infeasible")
    X = np.zeros((n, d))
    y = np.empty((n, 2))
    for i in range(n):
        idx = rng.choice(d, k, replace=False)
        X[i, idx] = 1
        y[i] = draw(idx, 2)
    v, _, sig = _variance(y[:, None, :])
    res = dict(var_f_hat=v, sigma2_hat=sig, M=n, R=2)
    mu = y.mean(1)
    if method == "OLS-LOF":
        coef, _, rank, _ = np.linalg.lstsq(X, mu, rcond=None)
        resid = mu - X @ coef
        if not sig and np.max(np.abs(resid)) <= 1e-11 * np.max(np.abs(y)):
            resid.fill(0)
        ss = resid @ resid
        df = n - rank
        return dict(
            **res,
            r_star_hat=ss / df - sig / 2,
            p_value=_ftest(2 * ss, df, n * sig, n),
            status="conditional_lof",
        )
    from sklearn.linear_model import RidgeCV, LassoCV

    split = 3 * n // 4
    model = (
        RidgeCV(alphas=np.logspace(-5, 5, 21))
        if method == "Ridge"
        else LassoCV(alphas=np.logspace(-5, 1, 25), cv=5, max_iter=20000, n_jobs=1)
    )
    model.fit(X[:split], mu[:split])
    pred = model.predict(X[split:])
    q = _u(y[split:] - pred[:, None])
    out = _approx(q)
    out["prediction_p_value"] = out.pop("p_value")
    return dict(**res, **out, status="prediction_risk", penalty=model.alpha_)


def fit_and_test(
    oracle_fn,
    d,
    k,
    budget_B,
    rng,
    method="OptContrast",
    R=2,
    noise_test="gaussian",
    s=None,
    rho=None,
    **kwargs,
):
    if method not in METHODS or not 2 <= k <= d // 2 or R < 2:
        raise ValueError("invalid method, k, or R")
    B = budget_B
    calls = 0

    def draw(S, r):
        nonlocal calls
        if calls + r > B:
            raise RuntimeError("budget exceeded")
        calls += r
        return [oracle_fn(S, int(seed)) for seed in rng.integers(2**63 - 1, size=r)]

    out = dict(
        method=method,
        d=d,
        k=k,
        p=k / d,
        budget_B=B,
        s=None,
        M=0,
        R=R,
        q_hat=NAN,
        r_star_hat=NAN,
        r_star_lo=NAN,
        r_star_hi=NAN,
        ci_lo=NAN,
        ci_hi=NAN,
        p_value=NAN,
        var_f_hat=NAN,
        sigma2_hat=NAN,
        r2_add_hat=None,
        r2_add_screened=True,
    )
    if method.startswith("Saunshi"):
        out.update(
            _stability(
                draw, rng, d, k, B, rho or (0.125 if method == "Saunshi23" else 0.25)
            )
        )
    elif method in ("Ridge", "Lasso", "OLS-LOF"):
        out.update(_regression(draw, rng, d, k, B, method))
    else:
        b = 3 if method == "WalshCube" else 2
        v = 2**b
        if s is None:
            s = {
                "SeedContrast": max(1, k // 4),
                "SingleSwap": 1,
                "CompHalf": k // 2,
                "WalshCube": k // 3,
            }.get(method) or select_optimal_scale(d, k)[0]
        if not 1 <= s <= k // b:
            raise ValueError("invalid block size")
        C, eig = _design(d, k, b, s)

        def blocks(m, r):
            return np.asarray(
                [
                    [draw(S, r) for S in _vertices(rng.permutation(d), k, s, b)]
                    for _ in range(m)
                ],
                float,
            )

        if method == "Adaptive":
            m0 = int(0.15 * B) // 8
            R = 2
            if m0 >= 2 and B - 8 * m0 >= 128:
                pilot = blocks(m0, 2)
                q = _u(C @ pilot).ravel()
                sig = pilot.var(2, ddof=1).mean()
                var0 = q.var(ddof=1) - 8 * sig * q.mean() - 16 * sig**2
                R = int(
                    np.clip(
                        round(1 + np.sqrt(32 * sig**2 / max(var0, 1e-12))),
                        2,
                        (B - calls) // 64,
                    )
                )
            out["pilot_calls"] = calls
        if method == "Unreplicated":
            R = 1
        m = (B - calls) // (v * R)
        out.update(s=s, R=R)
        if m < 3 or (method == "Adaptive" and m < 16):
            out.update(status="infeasible")
        elif R == 1:
            q = (C @ blocks(m, 1)).ravel() ** 2
            out.update(
                status="biased_control",
                M=m,
                q_hat=q.mean(),
                r_star_hat=2 * q.mean() / (min(eig[2:]) + max(eig[2:])),
            )
        else:
            out.update(analyze_blocks(blocks(m, R), C, eig, rng, noise_test, **kwargs))
    out.update(oracle_calls=calls, reject_05=bool(out["p_value"] <= 0.05))
    return out
