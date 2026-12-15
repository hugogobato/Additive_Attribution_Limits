"""WP-5.3: Generate publication-grade CIFAR-10 applied figures from WP-5.1 and WP-5.2 outputs.

Produces:
  1. figures/fig_app_decomp.png      — Three-way variance decomposition (W_1, R_*, sigma^2) across
                                        margin deciles for Frozen MLP probes and End-to-End ResNet-9.
  2. figures/fig_app_gain.png        — Upfront R_hat_* (B=512) vs. realized nonlinear-over-linear
                                        datamodel held-out gain (oracle external validation).
  3. figures/fig_app_saunshi.png     — Equal-budget (B=512) comparison vs. Saunshi23-Debiased &
                                        Cube4 detection across CIFAR-10 probes and ResNet-9.
  4. figures/fig_app_sensitivity.png — Sensitivity to init conditioning (random vs. fixed theta_0),
                                        slice fraction (p=0.5 vs. p=0.25), output scale, and backbone.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Clean publication styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 200,
})

C_W1 = "#2b6cb0"
C_RSTAR = "#dd6b20"
C_SIG2 = "#718096"
C_OPT = "#1a56db"
C_SAUN = "#e02424"
C_CUBE = "#057a55"


def fig_decomp(probe_df: pd.DataFrame, cnn_10k: pd.DataFrame | None):
    n_panels = 2 if (cnn_10k is not None and len(cnn_10k) > 0) else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 4.4), sharey=True)
    if n_panels == 1:
        axes = [axes]

    # Panel A: Frozen ResNet-18 2-layer MLP (d=128 semantic groups, B=512, margin)
    sub = probe_df[
        (probe_df["experiment"] == "ladder_group_mlp")
        & (probe_df["method"] == "OptContrast")
        & (probe_df["budget_B"] == 512)
        & (probe_df["metric"] == "margin")
    ]
    dec_a = sub.groupby("margin_decile")[["w1_hat", "r_star_hat", "sigma2_hat"]].mean()
    # Clip tiny negative estimates at 0 solely for stacked share visualization while annotating exact shares
    tot_a = np.maximum(dec_a["w1_hat"].clip(lower=0) + dec_a["r_star_hat"].clip(lower=0) + dec_a["sigma2_hat"].clip(lower=0), 1e-12)
    x = np.arange(1, 11)
    ax = axes[0]
    w1_s = dec_a["w1_hat"].clip(lower=0) / tot_a
    rs_s = dec_a["r_star_hat"].clip(lower=0) / tot_a
    sg_s = dec_a["sigma2_hat"].clip(lower=0) / tot_a
    ax.bar(x, w1_s, color=C_W1, label=r"Additive ($W_1$)")
    ax.bar(x, rs_s, bottom=w1_s, color=C_RSTAR, label=r"Non-additive ($R_*$)")
    ax.bar(x, sg_s, bottom=w1_s + rs_s, color=C_SIG2, label=r"SGD noise ($\sigma^2$)")
    ax.set_xlabel("Baseline Margin Decile (1 = Hardest / Boundary, 10 = Easiest)")
    ax.set_ylabel("Share of Total Prediction Variance")
    ax.set_title("CIFAR-10 Frozen-Feature MLP (d=128, B=512)")
    ax.set_xticks(x)
    ax.set_ylim(0, 1.05)

    if n_panels == 2:
        sub_c = cnn_10k[cnn_10k["method"] == "OptContrast"]
        dec_c = sub_c.groupby("rn9_margin_decile")[["w1_hat", "r_star_hat", "sigma2_hat"]].mean()
        tot_c = np.maximum(dec_c["w1_hat"].clip(lower=0) + dec_c["r_star_hat"].clip(lower=0) + dec_c["sigma2_hat"].clip(lower=0), 1e-12)
        w1_c = dec_c["w1_hat"].clip(lower=0) / tot_c
        rs_c = dec_c["r_star_hat"].clip(lower=0) / tot_c
        sg_c = dec_c["sigma2_hat"].clip(lower=0) / tot_c
        ax2 = axes[1]
        ax2.bar(x, w1_c, color=C_W1, label=r"Additive ($W_1$)")
        ax2.bar(x, rs_c, bottom=w1_c, color=C_RSTAR, label=r"Non-additive ($R_*$)")
        ax2.bar(x, sg_c, bottom=w1_c + rs_c, color=C_SIG2, label=r"SGD noise ($\sigma^2$)")
        ax2.set_xlabel("ResNet-9 Margin Decile (1 = Hardest / Boundary, 10 = Easiest)")
        ax2.set_title("End-to-End CIFAR-10 ResNet-9 (d=50,000, B=512, 10k test pts)")
        ax2.set_xticks(x)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "fig_app_decomp.png", bbox_inches="tight")
    plt.close(fig)


def fig_gain(val_df: pd.DataFrame):
    models = val_df["model_kind"].unique().tolist()
    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 4.5))
    if len(models) == 1:
        axes = [axes]
    titles = {
        "mlp_moderate": "Clean 2-Layer MLP (d=128)",
        "mlp_strong": "High-Capacity Label-Noise MLP (d=128)",
    }
    for ax, mk in zip(axes, models):
        sub = val_df[val_df["model_kind"] == mk]
        x = sub["upfront_r_star_hat"].values
        y = sub["oracle_mse_gain"].values
        rho, pval = spearmanr(x, y)
        sc = ax.scatter(x, y, c=sub["margin_decile"], cmap="viridis_r", alpha=0.8, s=28, edgecolors="white", linewidths=0.3)
        # Fit trend line
        coef = np.polyfit(x, y, 1)
        xs = np.linspace(np.percentile(x, 1), np.percentile(x, 99), 100)
        ax.plot(xs, coef[0] * xs + coef[1], color="#e02424", linestyle="--", linewidth=1.6)
        ax.set_xlabel(r"Upfront Minimax Audit $\hat{R}_*$ ($B=512$)")
        ax.set_ylabel(r"Realized Nonlinear-over-Linear Gain ($\mathrm{MSE}_{\mathrm{lin}} - \mathrm{MSE}_{\mathrm{nl}}$)")
        ax.set_title(f"{titles.get(mk, mk)}\nSpearman $\\rho = {rho:.3f}$ ($p = {pval:.1e}$)")
    cbar = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("Margin Decile (0 = Hardest, 9 = Easiest)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_app_gain.png", bbox_inches="tight")
    plt.close(fig)


def fig_saunshi(probe_df: pd.DataFrame, cnn_df: pd.DataFrame | None):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Probe ladder (d=128 & d=50,000) negative-estimate rate & detection rate vs Saunshi23
    exps = ["ladder_group_linear", "ladder_group_mlp", "ladder_group_mlp_labelnoise", "ladder_example_mlp"]
    labels = ["Group\nLinear", "Group\nMLP", "Group\nNoisy MLP", "Example\nMLP (50k)"]
    methods = ["OptContrast", "Cube4", "SaunshiTuned"]
    colors = [C_OPT, C_CUBE, C_SAUN]

    det_data = {m: [] for m in methods}
    for exp in exps:
        for m in methods:
            sub = probe_df[
                (probe_df["experiment"] == exp)
                & (probe_df["method"] == m)
                & (probe_df["metric"] == "margin")
                & (probe_df["budget_B"] >= 500)
            ]
            det_data[m].append(sub["reject_05"].mean() * 100 if len(sub) else np.nan)

    if cnn_df is not None and len(cnn_df) > 0:
        labels.append("ResNet-9\n(50k)")
        for m in methods:
            sub = cnn_df[(cnn_df["method"] == m) & (cnn_df["metric"] == "margin") & (cnn_df["budget_B"] >= 500)]
            det_data[m].append(sub["reject_05"].mean() * 100 if len(sub) else np.nan)

    x = np.arange(len(labels))
    w = 0.25
    ax = axes[0]
    for i, (m, col) in enumerate(zip(methods, colors)):
        ax.bar(x + (i - 1) * w, det_data[m], width=w, color=col, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Significant Non-Additivity Detected (% of 200 pts)")
    ax.set_title("Equal-Budget Detection Rate ($B \\approx 512$, $\\alpha=0.05$)")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False)

    # Panel B: Estimate stability (CI width / dispersion & negative estimate rate) on ResNet-9 (or Example MLP)
    ax2 = axes[1]
    src_df = cnn_df if (cnn_df is not None and len(cnn_df) > 0) else probe_df[probe_df["experiment"] == "ladder_example_mlp"]
    title_b = "ResNet-9 ($d=50{,}000, B\\approx 512$): Estimate Stability" if (cnn_df is not None and len(cnn_df) > 0) else "Example MLP ($d=50{,}000, B\\approx 512$)"
    opt_s = src_df[(src_df["method"] == "OptContrast") & (src_df["metric"] == "margin") & (src_df["budget_B"] >= 500)]
    sau_s = src_df[(src_df["method"] == "SaunshiTuned") & (src_df["metric"] == "margin") & (src_df["budget_B"] >= 500)]
    if len(opt_s) and len(sau_s):
        lo_q = np.nanpercentile(np.concatenate([opt_s["r_star_hat"], sau_s["r_star_hat"]]), 2)
        hi_q = np.nanpercentile(np.concatenate([opt_s["r_star_hat"], sau_s["r_star_hat"]]), 98)
        bins = np.linspace(lo_q, hi_q, 35)
        ax2.hist(sau_s["r_star_hat"], bins=bins, alpha=0.45, color=C_SAUN, label=f"SaunshiTuned (neg={100*(sau_s['r_star_hat']<0).mean():.1f}%)")
        ax2.hist(opt_s["r_star_hat"], bins=bins, alpha=0.70, color=C_OPT, label=f"OptContrast (neg={100*(opt_s['r_star_hat']<0).mean():.1f}%)")
        ax2.axvline(0, color="black", linestyle=":", linewidth=1.2)
        ax2.set_xlabel(r"Estimated Non-Additive Variance $\hat{R}_*$ (Correct-Class Margin)")
        ax2.set_ylabel("Count of Test Examples (out of 200)")
        ax2.set_title(title_b)
        ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIG / "fig_app_saunshi.png", bbox_inches="tight")
    plt.close(fig)


def fig_sensitivity(probe_df: pd.DataFrame, cnn_df: pd.DataFrame | None, cnn_sens: pd.DataFrame | None):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Init conditioning & slice fraction on ResNet-9 (fallback to MLP if no CNN)
    ax = axes[0]
    if cnn_df is not None and cnn_sens is not None and len(cnn_sens) > 0:
        base = cnn_df[(cnn_df["experiment"] == "opt_p50_rand") & (cnn_df["budget_B"] == 256) & (cnn_df["metric"] == "margin")]
        fix = cnn_sens[(cnn_sens["experiment"] == "opt_p50_fixedinit") & (cnn_sens["metric"] == "margin")]
        p25 = cnn_sens[(cnn_sens["experiment"] == "opt_p25_rand") & (cnn_sens["metric"] == "margin")]
        sets = [("Random init\n($p=0.5$)", base), ("Fixed init $\\theta_0$\n($p=0.5$)", fix), ("Random init\n($p=0.25$)", p25)]
        ax.set_title("ResNet-9 Sensitivity ($B=256$, $d=50{,}000$)")
    else:
        base = probe_df[(probe_df["experiment"] == "ladder_group_mlp") & (probe_df["method"] == "OptContrast") & (probe_df["budget_B"] == 512) & (probe_df["metric"] == "margin")]
        fix = probe_df[(probe_df["experiment"] == "sens_group_mlp_fixed_init") & (probe_df["budget_B"] == 512) & (probe_df["metric"] == "margin")]
        p25 = probe_df[(probe_df["experiment"] == "sens_group_mlp_p25") & (probe_df["budget_B"] == 512) & (probe_df["metric"] == "margin")]
        sets = [("Random init\n($p=0.5$)", base), ("Fixed init $\\theta_0$\n($p=0.5$)", fix), ("Random init\n($p=0.25$)", p25)]
        ax.set_title("MLP Probe Sensitivity ($d=128$)")

    names = [s[0] for s in sets]
    w1_m = [s[1]["w1_hat"].mean() for s in sets]
    rs_m = [s[1]["r_star_hat"].mean() for s in sets]
    sg_m = [s[1]["sigma2_hat"].mean() for s in sets]
    x = np.arange(len(names))
    w = 0.25
    ax.bar(x - w, w1_m, width=w, color=C_W1, label=r"Mean $\hat{W}_1$")
    ax.bar(x, rs_m, width=w, color=C_RSTAR, label=r"Mean $\hat{R}_*$")
    ax.bar(x + w, sg_m, width=w, color=C_SIG2, label=r"Mean $\hat{\sigma}^2$")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Mean Variance Component (Logit Margin)")
    ax.legend(frameon=False)

    # Panel B: Backbone & Output-Scale Consistency (ResNet-18 vs MobileNetV2 & Margin vs CE-Loss vs Prob)
    ax2 = axes[1]
    r18 = probe_df[(probe_df["experiment"] == "ladder_group_mlp") & (probe_df["method"] == "OptContrast") & (probe_df["budget_B"] == 512)]
    mv2 = probe_df[(probe_df["experiment"] == "sens_backbone_mobilenetv2") & (probe_df["method"] == "OptContrast") & (probe_df["budget_B"] == 512)]
    bars = [
        ("R18\nMargin", r18[r18["metric"] == "margin"]["r2_add_hat"].dropna()),
        ("R18\nCE Loss", r18[r18["metric"] == "ce_loss"]["r2_add_hat"].dropna()),
        ("R18\nProb", r18[r18["metric"] == "prob"]["r2_add_hat"].dropna()),
        ("MV2\nMargin", mv2[mv2["metric"] == "margin"]["r2_add_hat"].dropna()),
    ]
    ax2.boxplot([b[1].values for b in bars], tick_labels=[b[0] for b in bars], showfliers=False, patch_artist=True,
                boxprops=dict(facecolor="#ebf4ff", color=C_OPT), medianprops=dict(color=C_RSTAR, linewidth=2))
    ax2.set_ylabel(r"Additive Ceiling $\hat{R}^2_{\mathrm{add}} = 1 - \hat{R}_* / \widehat{\mathrm{Var}}(f)$")
    ax2.set_title("Backbone & Output-Scale Robustness ($d=128, B=512$)")
    ax2.set_ylim(0, 1.05)

    fig.tight_layout()
    fig.savefig(FIG / "fig_app_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def main():
    probe_df = pd.read_parquet(RES / "cifar_probe_audit.parquet")
    val_df = pd.read_parquet(RES / "cifar_validation_gain.parquet")
    cnn_df = pd.read_parquet(RES / "cifar_cnn_audit.parquet") if (RES / "cifar_cnn_audit.parquet").exists() else None
    cnn_10k = pd.read_parquet(RES / "cifar_cnn_all10k.parquet") if (RES / "cifar_cnn_all10k.parquet").exists() else None
    cnn_sens = pd.read_parquet(RES / "cifar_cnn_sensitivity.parquet") if (RES / "cifar_cnn_sensitivity.parquet").exists() else None

    fig_decomp(probe_df, cnn_10k)
    fig_gain(val_df)
    fig_saunshi(probe_df, cnn_df)
    fig_sensitivity(probe_df, cnn_df, cnn_sens)
    print("Generated all 4 WP-5.3 applied figures in figures/fig_app_*.png", flush=True)


if __name__ == "__main__":
    main()
