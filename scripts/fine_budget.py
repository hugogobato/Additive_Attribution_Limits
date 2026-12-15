"""Sensitivity to grid spacing, exact Gaussian power averaged over saved designs.
First crossing at actual cost on each feasible path, no interpolation.
"""

import numpy as np
import pandas as pd
from scripts.challenge import out, power, families, N


def rows():
    # Paths up to 384 calls for the original and high-d half-slice settings.
    # Each R choice is pre-specified and so are these sensitivity checks.
    for d in [128, 1024]:
        k = d // 2
        for method in [
            "Opt",
            "Thirds",
            "Balanced",
            "Cube3",
            "Cube4",
            "Cube5",
            "Cube6",
            "Resample",
        ]:
            E = np.load(out / f"{d}_{k}_{method}.npy").astype(float).cumsum(1)
            q = int(method[-1]) if method.startswith("Cube") else 2
            V = 1 << q
            for r in (2, 4, 6):
                for m in range(1, 384 // (r * V) + 1):
                    probs = power(E, V, V - 1 - q, r, 0.25, m)
                    for i, fam in enumerate(families):
                        p = probs[:, i].mean()
                        se = probs[:, i].std(ddof=1) / np.sqrt(N)
                        yield (d, method, fam, r, m, m * V * r, p, se)


def table():
    df = pd.DataFrame(rows(), columns="d method family R M cost power se".split())
    df.to_csv("results/fine.csv", index=False)
    for floor in [1, 3]:
        # Hoeffding over all means as a more conservative sensitivity interval
        # for the gate, in addition to pointwise MC errors.
        keys = ["d", "method", "family"]
        x = df[df.M >= floor]
        delta = 0.95 * np.sqrt(np.log(2 * len(df) / 0.05) / (2 * N))
        tab = x.groupby(keys).size().to_frame("n_cells")
        for z, lab in [(0, "point"), (1.96, "point95"), (None, "uniform95")]:
            half = delta if z is None else z * x.se
            for a, label in [(1, "early"), (-1, "late")]:
                idx = (x.power + a * half) >= 0.8
                tab[lab + "_" + label] = (
                    x[idx]
                    .groupby(keys)
                    .cost.min()
                    .reindex(tab.index)
                    .fillna(385)
                    .astype(int)
                )
        tab.to_csv(f"results/cost80_m{floor}.csv")
        print("m >=", floor, "simultaneous Hoeffding margin", delta)
        print(tab.unstack("family").point_early)
        print(
            tab[
                tab.index.get_level_values(1).isin(["Opt", "Thirds", "Cube5"])
            ].to_string()
        )


if __name__ == "__main__":
    table()
