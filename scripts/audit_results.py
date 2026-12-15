"""Post-run integrity checks, independent of both simulation loops."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import f, poisson
from scipy.special import betainc
import yaml, itertools


def conditional():
    grid = pd.read_csv("results/conditional_power.csv")
    c = yaml.safe_load(Path("configs/challenge.yaml").read_text())
    key = "d k method budget R sigma2 family".split()
    assert not grid[key].duplicated().any() and grid.notna().all().all()
    expected = set()
    for d, frac in itertools.product(c["d"], c["k_over_d"]):
        k = int(d * frac)
        names = (
            list(c["designs"])[:5]
            + c["designs"]["Controls"]
            + ["Cube" + str(j) for j in range(3, 7)]
        )
        if frac == 0.5:
            names.remove("Split")
        for name, B, r, sig, fam in itertools.product(
            names, c["budgets"], c["fixed_R"], c["sigma2"], c["families"]
        ):
            V = 2 ** int(name[-1]) if name.startswith("Cube") else 4
            if V * r <= B:
                expected.add((d, k, name, B, r, sig, fam))
    assert set(grid[key].itertuples(index=False, name=None)) == expected
    assert (grid.calls <= grid.budget).all() and (
        grid.calls == grid.R * grid.blocks * grid.vertices
    ).all()
    print("Conditional power cells", len(grid))
    # Verify noncentral F by the Poisson mixture of incomplete beta functions.
    err = []
    for d, k, method in [
        (128, 64, "Opt"),
        (128, 64, "Thirds"),
        (1024, 512, "Opt"),
        (1024, 512, "Thirds"),
        (1024, 256, "Split"),
        (64, 32, "Cube5"),
    ]:
        arr = np.load(f"results/conditional/{d}_{k}_{method}.npy").astype(float)
        for r in [2, 4, 6]:
            rows = grid.query(
                "method==@method and d==@d and k==@k and R==@r and sigma2==.25 and budget==256"
            )
            for row in rows.itertuples():
                i = c["families"].index(row.family)
                m = row.blocks
                h = arr[:, :m, i].sum(1) * r / (2 * row.sigma2)
                a = m * row.rank
                b = m * row.vertices * (r - 1)
                t = f.isf(0.05, a, b)
                j = np.arange(int(poisson.ppf(1 - 1.0e-13, h.max())) + 3)
                p = poisson.pmf(j[None, :], h[:, None]) @ betainc(
                    b / 2, a / 2 + j, b / (a * t + b)
                )
                err.append(abs(row.power - p.mean()))
    print(
        "Independent beta mixtures",
        len(err),
        "max discrepancy incl float32 storage",
        max(err),
    )
    assert max(err) < 1e-6
    # Compare against any eligible alternative. Never use a same-law copy.
    group = ["d", "k", "sigma2", "family"]
    rivals = grid.method.isin(
        ["Cube3", "Cube4", "Cube5", "Cube6", "Thirds", "Split", "Resample"]
    )

    def costs(x):
        return x[x.power >= 0.8].groupby(group).budget.min()

    tab = pd.concat(
        [
            costs(grid[grid.method == "Opt"]).rename("opt"),
            costs(grid[rivals]).rename("best_competitor"),
        ],
        axis=1,
    )
    print(
        "Budget flags across full core", len(tab), "missing", tab.isna().sum().to_dict()
    )
    print((tab.opt / tab.best_competitor).value_counts())
    print(tab[tab.opt * 2 <= tab.best_competitor])
    tab.to_csv("results/budget_gate.csv")
    grid[
        grid.method.isin(
            ["Opt", "SingleSwap", "CompHalf", "SeedContrast", "Cube3", "Thirds"]
        )
    ].to_parquet("results/sim_ablations.parquet", index=False)
    fine = pd.read_csv("results/fine.csv")
    print("Fine budget means", len(fine))
    for floor in [1, 16]:
        df = fine[fine.M >= floor]
        keys = ["d", "family"]
        rad = 0.95 * np.sqrt(np.log(2 * len(fine) / 0.05) / (2 * 1000))
        opt = df.query('method=="Opt"')
        rival = df.query('method=="Thirds"')
        report = pd.DataFrame(
            dict(
                opt=opt[opt.power >= 0.8].groupby(keys).cost.min(),
                thirds=rival[rival.power >= 0.8].groupby(keys).cost.min(),
                opt_earliest=opt[opt.power + rad >= 0.8].groupby(keys).cost.min(),
                thirds_latest=rival[rival.power - rad >= 0.8].groupby(keys).cost.min(),
            )
        )
        print("Minimum blocks", floor, "Monte Carlo sensitivity radius", rad)
        print(report.to_string())
        assert (
            len(report) == 8 and (report.opt_earliest * 2 > report.thirds_latest).all()
        )
        report.to_csv(f"results/requirements_floor{floor}.csv")
    return grid


def realized(grid):
    df = pd.read_csv("results/sim_summary_main.csv")
    root = Path("results/sim_main.parquet")
    paths = list(root.glob("*.parquet"))
    assert len(paths) == 119 and df.task_hash.nunique() == 119
    print("Noisy shards", len(paths), "cells", len(df), "rows", df.N.sum())
    groups = 0
    for path in sorted(paths):
        z = pd.read_parquet(path)
        assert z.run_id.is_unique and (z.oracle_calls <= z.budget_B).all()
        assert z.task_hash.nunique() == 1 and z.r_star_hat.notna().all()
        if z.method.iloc[0] == "Adaptive":
            z["R"] = 0
        for (B, r), block in z.groupby(["budget_B", "R"]):
            rows = df[
                (df.task_hash == block.task_hash.iloc[0])
                & (df.budget_B == B)
                & (df.R == r)
            ]
            assert len(rows) == 1 and sorted(block.rep_id) == list(range(1000))
            row = rows.iloc[0]
            err = block.r_star_hat - block.r_star_true
            assert np.isclose(np.sqrt(np.mean(err**2)), row.rmse)
            if np.isfinite(row.power):
                assert np.isclose((block.p_value <= 0.05).mean(), row.power)
                cover = (block.ci_lo <= block.r_star_true) & (
                    block.r_star_true <= block.ci_hi
                )
                assert np.isclose(cover.mean(), row.coverage)
            groups += 1
    assert groups == len(df)
    core = df.query(
        'dgp_or_task in [5,9] and family in ["diffuse2","sparse2","cubic","threshold"] and method in ["OptContrast","Thirds"]'
    )
    z = []
    for row in core.itertuples():
        name = "Opt" if row.method == "OptContrast" else row.method  # noqa: F841
        cond = grid.query(
            "method==@name and d==128 and k==64 and sigma2==.25 and family==@row.family and R==@row.R and budget==@row.budget_B"
        ).iloc[0]
        z.append(
            (row.power - cond.power)
            / np.sqrt(cond.se**2 + cond.power * (1 - cond.power) / 1000)
        )
    print(
        "Direct vs conditional comparisons",
        len(z),
        "largest absolute discrepancy in MC standard errors",
        max(abs(np.array(z))),
    )
    assert max(abs(np.array(z))) < 5
    print(
        core.query("budget_B==256 and R==6")[
            ["method", "family", "power", "power_lo", "power_hi", "rmse", "coverage"]
        ].to_string(index=False)
    )
    print("RMSE precision/share flagged", df.precision_flag.mean())
    print("Crossover at B=256")
    print(
        pd.read_parquet("results/sim_crossover.parquet")
        .query("budget==256 and sigma2==.25")
        .pivot(index="d", columns="method", values="power")
    )
    print(
        pd.read_csv("results/cv_risk.csv")
        .groupby(["method", "d", "truth"])
        .risk.agg(["mean", "sem", "count"])
    )


if __name__ == "__main__":
    realized(conditional())
