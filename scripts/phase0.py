"""Phase 0 only. Exact spectra and matched toy checks. Python 3 + NumPy."""

from fractions import Fraction as F
from math import comb, prod
import numpy as np


def spectrum(d, k, t):
    # Average over a distance-t neighbor of an anchor splitting l designated pairs.
    return [
        F(
            sum(
                (-1) ** i * comb(l, i) * comb(k - l, t - i) * comb(d - k - l, t - i)
                for i in range(min(l, t) + 1)
            ),
            comb(k, t) * comb(d - k, t),
        )
        for l in range(k + 1)
    ]


def response(d, k, design):
    def avg(law):
        return [
            sum(p * v for p, v in zip(law, col))
            for col in zip(*(spectrum(d, k, t) for t in range(k + 1)))
        ]

    if design == "iid":

        def law(j):
            return [
                F(comb(k, t) * j**t * (3 - j) ** (k - t), 3**k) for t in range(k + 1)
            ]

        x = y = avg(law(1))
        z = avg(law(2))
    else:
        a, b = design
        x, y, z = [spectrum(d, k, t) for t in (a, b, a + b)]
    w = [4 * (1 - u - v + r) for u, v, r in zip(x, y, z)]
    assert w[0] == w[1] == 0 and min(w) >= 0
    return w[2:]


def summary(w):
    lo, hi = min(w), max(w)
    return tuple(
        round(float(v), 6) for v in (w[0], w[1], lo, hi, (hi - lo) / (hi + lo))
    )


def checks():
    for d in (32, 128, 512):
        k = d // 2
        for a in [1, k // 4]:
            w = response(d, k, (a, a))
            assert min(w) == w[0] == F(128 * (d - 1) * a * a, d * d * (d - 2))
            print(d, a, summary(w))
        assert not any(response(d, k, (k // 2, k // 2))[1::2])
    for d, k in [(32, 16), (128, 64), (128, 32), (128, 16), (512, 256)]:
        s = min(k // 2, round(2 * k * (d - k) / (3 * d)))
        for t in sorted({s, min(k // 2, s + 1)}):
            print(d, k, t, summary(response(d, k, (t, t))))


D, K = 128, 64
N = 2000
DESIGNS = [(22, 22), (21, 21), (22, 21), "iid", (32, 32)]
FAMILIES = [(2, 30), (2, 1), (3, 20)]


def signals(rank, labels):
    # rank < K indicates membership. Matching uses ranks j and j+K.
    direction = labels[np.arange(len(rank))[:, None], rank % K]
    base = rank < K

    def vertex(mask):
        x = (base ^ ((direction & mask) > 0)).astype(float)
        out = []
        for l, n in FAMILIES:
            prob = 2**l * prod(
                (K - i) ** 2 / ((D - 2 * i) * (D - 2 * i - 1)) for i in range(l)
            )
            diff = x[:, 0 : 2 * l * n : 2] - x[:, 1 : 2 * l * n : 2]
            out.append(
                diff.reshape(len(x), n, l).prod(axis=2).sum(axis=1)
                * (0.1 / (prob * n)) ** 0.5
            )
        return np.stack(out, axis=1)

    return vertex(0) - vertex(1) - vertex(2) + vertex(3)


def toy():
    rng = np.random.default_rng(np.random.SeedSequence([20260419, 0, 0]))
    # Under null the sum of squared replicate means divided by pooled
    # residual variance has F(M,3M) law after multiplying by R.
    critical = {}
    for m in [16, 32]:
        critical[m] = np.quantile(
            3 * rng.chisquare(m, 200000) / rng.chisquare(3 * m, 200000), 0.95
        )
    records = []
    for _ in range(N // 50):
        n = 50 * 32
        rank = rng.permuted(np.tile(np.arange(D), (n, 1)), axis=1)
        iid = rng.integers(0, 3, (n, K))
        noise = rng.normal(size=(n, 4))
        mean = noise.mean(axis=1)
        var = noise.var(axis=1, ddof=1)
        columns = [np.zeros((n, 1))]
        for design in DESIGNS:
            if design == "iid":
                labels = iid
            else:
                a, b = design
                labels = np.broadcast_to(
                    np.repeat([1, 2, 0], [a, b, K - a - b]), (n, K)
                )
            columns.append(signals(rank, labels))
        signal = np.concatenate(columns, axis=1)
        records.append(
            np.stack(
                [
                    (signal + mean[:, None]) ** 2,
                    np.broadcast_to(var[:, None], signal.shape),
                ],
                axis=-1,
            ).reshape(50, 32, -1, 2)
        )
    data = np.concatenate(records)
    for m in [16, 32]:
        a, v = np.moveaxis(data[:, :m], -1, 0)
        q = a - v / 4
        ftest = 4 * a.mean(axis=1) > critical[m] * v.mean(axis=1)
        ttest = q.mean(axis=1) * m**0.5 > ({16: 1.75305, 32: 1.69552}[m]) * q.std(
            axis=1, ddof=1
        )
        print("B", 16 * m, "null F,t", ftest[:, 0].mean(), ttest[:, 0].mean())
        for j, design in enumerate(DESIGNS):
            w = response(D, K, design)
            norm = float((min(w) + max(w)) / 2)
            s = slice(1 + 3 * j, 4 + 3 * j)
            print(
                design,
                summary(w),
                "Rhat",
                np.round(q[:, :, s].mean(axis=(0, 1)) / norm, 4),
                "F",
                ftest[:, s].mean(axis=0),
                "t",
                ttest[:, s].mean(axis=0),
            )


if __name__ == "__main__":
    checks()
    toy()
