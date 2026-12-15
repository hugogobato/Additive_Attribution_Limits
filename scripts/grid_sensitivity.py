"""Post hoc check of budget-grid ties and jumps. Compare only distinct four-vertex designs."""

import numpy as np
import pandas as pd
from scripts.challenge import families, out, power, N
from scipy.stats import f, ncf


def compare():
    rows = []
    for d in (64, 128, 1024):
        for k in (d // 4, d // 2):
            for name in ["Opt", "Thirds" if k * 2 == d else "Split"]:
                energy = np.load(out / f"{d}_{k}_{name}.npy").astype(float).cumsum(1)
                for r in (2, 4, 6):
                    for sig in (0.05, 0.25, 0.5):
                        # Include all whole-block budgets through 2048, stop
                        # once all families have crossed 80% even at M >=16.
                        for m in range(1, 2048 // (4 * r) + 1):
                            p = power(energy, 4, 1, r, sig, m)
                            a = p.mean(0)
                            se = p.std(0, ddof=1) / np.sqrt(N)
                            for i, fam in enumerate(families):
                                rows.append(
                                    (d, k, name, sig, r, m, 4 * r * m, fam, a[i], se[i])
                                )
                            if m >= 16 and min(a) > 0.82:
                                break
    base = pd.DataFrame(
        rows, columns="d k method sigma2 R M cost family power se".split()
    )
    base.to_csv("results/grid_sensitivity.csv", index=False)
    for floor in (1, 16):
        eligible = base[(base.M >= floor) & (base.power >= 0.8)]
        keys = ["d", "k", "sigma2", "family"]
        winners = eligible.groupby(keys + ["method"]).cost.min().unstack()
        winners["random"] = winners[["Thirds", "Split"]].min(axis=1)
        winners["ratio"] = winners.random / winners.Opt
        assert len(winners) == 72 and winners.ratio.notna().all()
        print(
            "Floor",
            floor,
            "wins",
            (winners.ratio >= 2).sum(),
            "max",
            winners.ratio.max(),
        )
        print(winners.nlargest(5, "ratio"))
        winners.to_csv(f"results/grid_costs_floor{floor}.csv")
        # For any budget no greater than half the comparator's first crossing,
        # allow the pilot to choose any R and main M meeting its constraints.
        # Discarded pilot is independent of main data, so the unconditional
        # power is no greater than the most powerful fixed main configuration.
        bound = []
        for (d, k), data in winners.groupby(level=[0, 1]):
            E = np.load(out / f"{d}_{k}_Opt.npy").astype(float).cumsum(1)
            for (dd, kk, sig, fam), z in data.iterrows():
                i = families.index(fam)
                B = int(z.random / 2)
                best = 0.0
                for R in range(2, B // 64 + 1):
                    for m in range(16, B // (4 * R) + 1):
                        p = 1 - ncf.cdf(
                            f.isf(0.05, m, 4 * m * (R - 1)),
                            m,
                            4 * m * (R - 1),
                            R * E[:, m - 1, i] / sig,
                        )
                        best = max(best, p.mean())
                bound.append((d, k, sig, fam, B, best))
        upper = pd.DataFrame(
            bound, columns="d k sigma2 family budget best_power".split()
        )
        print("Adaptive relaxed maximum, zero if infeasible", upper.best_power.max())
        upper.to_csv(f"results/pilot_bound_floor{floor}.csv", index=False)


if __name__ == "__main__":
    compare()
