"""Render Phase 4 diagnostics from saved tables. All error bars are pointwise."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": "#263946",
        "text.color": "#142C3B",
        "ytick.color": "#465461",
        "xtick.color": "#465461",
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#DFE6EB",
        "grid.linewidth": 0.8,
    }
)
OUT = Path("figures")
OUT.mkdir(exist_ok=True)
families = ["diffuse2", "sparse2", "cubic", "threshold"]
titles = ["Diffuse quadratic", "Sparse quadratic", "Cubic", "Threshold"]
colors = ["#126392", "#DD6529", "#148671", "#705591", "#A9B1B9"]


def finish(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=170, facecolor="white")
    plt.close(fig)


def head(fig, title, second):
    fig.text(0.055, 0.937, title, weight="bold", fontsize=16)
    fig.text(0.055, 0.885, second, fontsize=10.4, color="#465461")


def power_panel():
    df = pd.read_csv("results/fine.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True, sharey=True)
    head(
        fig,
        "Random thirds closely track fixed exchanges",
        "128 groups, 64 selected  ·  10% interaction variance  ·  Gaussian noise variance 0.25  ·  Four replicates per subset",
    )
    for ax, fam, title in zip(axes.flat, families, titles):
        ax.axhline(0.8, c="#6D7B86", lw=0.9, ls="--")
        for i, (method, lab) in enumerate(
            [
                ("Opt", "Fixed exchanges"),
                ("Thirds", "Random thirds"),
                ("Resample", "Independent resampling"),
            ]
        ):
            data = df.query(
                "d==128 and method==@method and R==4 and family==@fam and cost>=64"
            )
            x, y, e = data.cost.values, data.power.values, data.se.values
            ax.fill_between(
                x, y - 1.96 * e, y + 1.96 * e, color=colors[i], alpha=0.16, lw=0
            )
            ax.plot(
                x, y, color=colors[i], label=lab, lw=2, linestyle=["-", "--", ":"][i]
            )
        ax.set_title(title, fontsize=11)
        ax.set(
            ylim=(0.15, 1),
            yticks=[0.2, 0.4, 0.6, 0.8, 1],
            xlim=(60, 388),
            xticks=[64, 128, 192, 256, 320, 384],
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.tick_params(length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Rejection probability")
    for ax in axes[1]:
        ax.set_xlabel("Training calls")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.045, 0.862),
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.10, right=0.96, bottom=0.15, top=0.756, hspace=0.34, wspace=0.12
    )
    fig.text(
        0.055,
        0.039,
        "Dashed horizontal line marks 80% power. Bands show pointwise 95% Monte Carlo intervals over 1,000 designs.",
        fontsize=9,
    )
    finish(fig, "fig_sim_power")


def ablations():
    df = pd.read_csv("results/sim_summary_main.csv")
    df = df.query(
        "dgp_or_task in [5,9] and budget_B==256 and sigma2==.25 and family in @families"
    )
    series = [
        ("OptContrast", 4, "Fixed, R=4"),
        ("OptContrast", 6, "Fixed, R=6"),
        ("Thirds", 6, "Thirds, R=6"),
        ("Adaptive", 0, "Pilot allocation"),
        ("SeedContrast", 4, "Quarter swaps"),
        ("SingleSwap", 4, "Single swap"),
        ("CompHalf", 4, "Complement"),
        ("WalshCube", 4, "8-vertex cube"),
        ("SaunshiTuned", 2, "Covariance fit"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 5.8), sharey=True)
    head(
        fig,
        "Power depends on the interaction type",
        "128 groups, 64 selected  ·  Budget of 256 calls  ·  Gaussian noise variance 0.25  ·  10% interaction variance",
    )
    for ax, fam, title in zip(axes, families, titles):
        ax.axvline(0.8, lw=1, c="#6D7B86", ls="--")
        for j, (method, r, lab) in enumerate(series):
            x = df.query("method==@method and R==@r and family==@fam")
            if method == "SaunshiTuned":
                x = x.query("rho==.25")
            assert len(x) == 1
            x = x.iloc[0]
            c = colors[0 if j < 2 else 1 if j == 2 else 2]
            ax.errorbar(
                x.power,
                -j,
                xerr=[[x.power - x.power_lo], [x.power_hi - x.power]],
                color=c,
                fmt="o",
                ms=5,
                lw=1.5,
                capsize=2,
            )
        ax.set_title(title, fontsize=10.7)
        ax.set(
            xlim=(-0.02, 1.02),
            xticks=[0, 0.5, 1],
            yticks=-np.arange(len(series)),
            yticklabels=[s[-1] for s in series],
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.tick_params(length=0, pad=6)
    fig.subplots_adjust(left=0.19, right=0.96, bottom=0.2, top=0.78, wspace=0.19)
    fig.text(
        0.055,
        0.05,
        "Pointwise 95% Wilson intervals from 1,000 trials. Covariance fit uses correlations 0, 0.25 and 0.5 plus a separate total.\nThe vertical line marks 80% power. With six replicates, ten complete quartets use 240 calls.",
        fontsize=9,
    )
    finish(fig, "fig_sim_ablations")


def crossover():
    df = pd.read_parquet("results/sim_crossover.parquet").query(
        "sigma2==.25 and d<=1024"
    )
    a = df.pivot(index="d", columns=["method", "budget"], values="power")
    diff = (a["Opt-R4"] - a["OLS-LOF"]) * 100
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    head(
        fig,
        "Regression gains power at small group counts",
        "Power difference in percentage points, quartet minus regression  ·  10% diffuse quadratic signal",
    )
    data = diff.to_numpy()
    ax.imshow(
        data,
        aspect="auto",
        cmap=mpl.colormaps["RdBu"].with_extremes(bad="#F1F3F5"),
        vmin=-18,
        vmax=18,
    )
    for i, j in np.ndindex(data.shape):
        v = data[i, j]
        ax.text(
            j,
            i,
            "infeasible" if np.isnan(v) else f"{v:+.1f}",
            ha="center",
            va="center",
            color="white" if abs(v) > 11 else "#142C3B",
        )
    ax.set(
        xticks=np.arange(len(diff.columns)),
        xticklabels=diff.columns,
        yticks=np.arange(len(diff)),
        yticklabels=diff.index,
        xlabel="Training budget",
        ylabel="Training groups",
    )
    ax.tick_params(length=0, pad=6)
    ax.grid(False)
    fig.subplots_adjust(left=0.14, right=0.94, top=0.81, bottom=0.21)
    fig.text(
        0.055,
        0.04,
        "Half-size masks and Gaussian noise variance 0.25. Regression uses two replicates per mask, quartets use four.\nInfeasible cells have no guaranteed residual degrees of freedom. Each estimate averages 1,000 designs.",
        fontsize=8.8,
    )
    finish(fig, "fig_sim_crossover")


if __name__ == "__main__":
    power_panel()
    ablations()
    crossover()
