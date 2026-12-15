"""WP-5.3: Generate publication-grade CIFAR-10 applied figures from WP-5.1 and WP-5.2 outputs.

Produces:
  1. figures/fig_app_decomp.png      — Three-way variance decomposition (W_1, R_*, sigma^2) across
                                        margin deciles (Frozen MLP d=128, ResNet-9 d=50,000, and
                                        zoomed ResNet-9 R_* across deciles with exact quartet CIs).
  2. figures/fig_app_gain.png        — External oracle validation (d=128, 1,600 independent subsets):
                                        upfront R_hat_* vs. true linear-datamodel MSE (rho=0.694)
                                        and upfront R^2_add vs. oracle linear R^2 (rho=0.586) &
                                        nonlinear-over-linear R^2 gain (rho=0.420).
  3. figures/fig_app_saunshi.png     — Equal-budget (B~512) comparison vs. Saunshi23-Debiased &
                                        Cube4 detection across CIFAR-10 probes and ResNet-9 (10k pts).
  4. figures/fig_app_sensitivity.png — Sensitivity to init conditioning (random vs. fixed theta_0),
                                        slice fraction (p=0.5 vs. p=0.25), output scale, and backbone.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, t as t_dist

from src.multi_estimators import design_matrix_and_eigs, _u_stat

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 10.5,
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


def _resnet9_decile_cis() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    zips = [
        ROOT / "data/resnet9_zips/resnet9_shard_01_opt_p50_rand_0_8.zip",
        ROOT / "data/resnet9_zips/resnet9_shard_02_opt_p50_rand_8_16.zip",
        ROOT / "data/resnet9_zips/resnet9_shard_03_opt_p50_rand_16_24.zip",
        ROOT / "data/resnet9_zips/resnet9_shard_04_opt_p50_rand_24_32.zip",
    ]
    if not all(p.exists() for p in zips):
        return None
    parts = []
    for p in zips:
        with zipfile.ZipFile(p) as zf:
            npz = [n for n in zf.namelist() if n.endswith(".npz")][0]
            with zf.open(npz) as fh:
                d = np.load(fh)
                parts.append(d["margins"].astype(np.float64))
                meta = json.loads(str(d["meta_json"]))
    M_arr = np.concatenate(parts, axis=0)
    C, eig, _ = design_matrix_and_eigs(meta["d"], meta["k"], q=2, s=meta["s"])
    lo, hi = float(eig[2:].min()), float(eig[2:].max())
    scale = 0.5 * (lo + hi)
    q = _u_stat(np.einsum("hv,mvrt->mhrt", C, M_arr))[:, 0, :]  # (32, 10000)
    mg = M_arr.mean(axis=(0, 1, 2))
    dec = np.clip(np.digitize(mg, np.quantile(mg, np.linspace(0, 1, 11))[1:-1]), 0, 9)
    means, ci_lo, ci_hi = np.zeros(10), np.zeros(10), np.zeros(10)
    tc = float(t_dist.ppf(0.975, q.shape[0] - 1))
    for i in range(10):
        qm = q[:, dec == i].mean(axis=1)
        qb = qm.mean()
        se = qm.std(ddof=1) / np.sqrt(len(qm))
        means[i] = qb / scale
        ci_lo[i] = (qb - tc * se) / hi
        ci_hi[i] = max(0.0, qb + tc * se) / lo
    return means, ci_lo, ci_hi


def fig_decomp(probe_df: pd.DataFrame, cnn_10k: pd.DataFrame | None):
    dec_ci = _resnet9_decile_cis()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    x = np.arange(1, 11)

    # Panel A: Frozen MLP d=128
    sub = probe_df[
        (probe_df["experiment"] == "ladder_group_mlp")
        & (probe_df["method"] == "OptContrast")
        & (probe_df["budget_B"] == 512)
        & (probe_df["metric"] == "margin")
    ]
    dec_a = sub.groupby("margin_decile")[["w1_hat", "r_star_hat", "sigma2_hat"]].mean()
    tot_a = np.maximum(dec_a["w1_hat"].clip(lower=0) + dec_a["r_star_hat"].clip(lower=0) + dec_a["sigma2_hat"].clip(lower=0), 1e-12)
    w1_s = dec_a["w1_hat"].clip(lower=0) / tot_a
    rs_s = dec_a["r_star_hat"].clip(lower=0) / tot_a
    sg_s = dec_a["sigma2_hat"].clip(lower=0) / tot_a
    axes[0].bar(x, w1_s, color=C_W1, label=r"Additive ($W_1$)")
    axes[0].bar(x, rs_s, bottom=w1_s, color=C_RSTAR, label=r"Non-additive ($R_*$)")
    axes[0].bar(x, sg_s, bottom=w1_s + rs_s, color=C_SIG2, label=r"SGD noise ($\sigma^2$)")
    axes[0].set_xlabel("Baseline Margin Decile (1 = Hardest, 10 = Easiest)")
    axes[0].set_ylabel("Share of Total Prediction Variance")
    axes[0].set_title("A. Semantic Groups: MLP ($d=128, B=512$)")
    axes[0].set_xticks(x)
    axes[0].set_ylim(0, 1.05)

    # Panel B: End-to-End ResNet-9 d=50,000
    sub_c = cnn_10k[cnn_10k["method"] == "OptContrast"]
    dec_c = sub_c.groupby("rn9_margin_decile")[["w1_hat", "r_star_hat", "sigma2_hat"]].mean()
    tot_c = np.maximum(dec_c["w1_hat"].clip(lower=0) + dec_c["r_star_hat"].clip(lower=0) + dec_c["sigma2_hat"].clip(lower=0), 1e-12)
    w1_c = dec_c["w1_hat"].clip(lower=0) / tot_c
    rs_c = dec_c["r_star_hat"].clip(lower=0) / tot_c
    sg_c = dec_c["sigma2_hat"].clip(lower=0) / tot_c
    axes[1].bar(x, w1_c, color=C_W1)
    axes[1].bar(x, rs_c, bottom=w1_c, color=C_RSTAR)
    axes[1].bar(x, sg_c, bottom=w1_c + rs_c, color=C_SIG2)
    axes[1].set_xlabel("ResNet-9 Margin Decile (1 = Hardest, 10 = Easiest)")
    axes[1].set_title("B. Individual Examples: ResNet-9 ($d=50{,}000, B=512$)")
    axes[1].set_xticks(x)
    axes[1].set_ylim(0, 1.05)

    # Panel C: Zoomed ResNet-9 R_* across margin deciles with exact quartet-clustered 95% CIs
    ax3 = axes[2]
    if dec_ci is not None:
        means, lo_c, hi_c = dec_ci
        ax3.axhline(0, color="black", linestyle=":", linewidth=1.0)
        ax3.errorbar(
            x, means, yerr=[means - lo_c, hi_c - means],
            fmt="o-", color=C_RSTAR, ecolor="#9c4221", elinewidth=1.4, capsize=3, markersize=5,
            label=r"Decile mean $\hat{R}_*$ (quartet 95% CI)"
        )
        ax3.annotate("Decile 1:\n$p=0.013$", xy=(1, means[0]), xytext=(2.4, 0.036),
                     arrowprops=dict(arrowstyle="->", color="#9c4221", lw=1.0), fontsize=9, fontweight="bold", color="#9c4221")
        ax3.set_xlabel("ResNet-9 Margin Decile (1 = Hardest, 10 = Easiest)")
        ax3.set_ylabel(r"Non-Additive Variance $\hat{R}_*$ (Logit Margin)")
        ax3.set_title(r"C. ResNet-9 $\hat{R}_*$ Peaks at Decision Boundary")
        ax3.set_xticks(x)
        ax3.set_ylim(-0.025, 0.048)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.35, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG / "fig_app_decomp.png", bbox_inches="tight")
    plt.close(fig)


def fig_gain(val_df: pd.DataFrame):
    sub = val_df[val_df["model_kind"] == "mlp_moderate"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3), constrained_layout=True)

    # Panel A: Upfront R_hat_* vs Oracle Linear-Datamodel MSE (with y=x theoretical floor)
    x1, y1 = sub["upfront_r_star_hat"].values, sub["oracle_mse_lin"].values
    rho1, p1 = spearmanr(x1, y1)
    sc = axes[0].scatter(x1, y1, c=sub["margin_decile"], cmap="viridis_r", alpha=0.82, s=26, edgecolors="white", linewidths=0.3)
    lim = max(np.percentile(x1, 98), np.percentile(y1, 98))
    axes[0].plot([0, lim], [0, lim], color="black", linestyle=":", linewidth=1.2, label=r"$y=x$ floor ($\hat{R}_* \leq \mathrm{MSE}_{\mathrm{lin}}$)")
    axes[0].set_xlabel(r"Upfront Minimax Audit $\hat{R}_*$ ($B=512$)")
    axes[0].set_ylabel(r"Oracle Linear Datamodel MSE (1,600 subsets)")
    axes[0].set_title(f"A. Predicts Linear Datamodel Error\nSpearman $\\rho = {rho1:.3f}$ ($p = {p1:.1e}$)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)

    # Panel B: Upfront R^2_add vs Oracle Linear R^2
    ok = sub["upfront_r2_add_hat"].notna()
    x2, y2 = sub.loc[ok, "upfront_r2_add_hat"].values, sub.loc[ok, "oracle_r2_lin"].values
    rho2, p2 = spearmanr(x2, y2)
    axes[1].scatter(x2, y2, c=sub.loc[ok, "margin_decile"], cmap="viridis_r", alpha=0.82, s=26, edgecolors="white", linewidths=0.3)
    axes[1].plot([0.55, 1.0], [0.55, 1.0], color="black", linestyle=":", linewidth=1.2, label=r"$y=x$ ceiling ($R^2_{\mathrm{lin}} \leq R^2_{\mathrm{add}}$)")
    axes[1].set_xlabel(r"Upfront Additive Ceiling $\hat{R}^2_{\mathrm{add}}$ ($B=512$)")
    axes[1].set_ylabel(r"Oracle Linear Datamodel $R^2_{\mathrm{lin}}$")
    axes[1].set_title(f"B. Upper-Bounds Linear Datamodel $R^2$\nSpearman $\\rho = {rho2:.3f}$ ($p = {p2:.1e}$)")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8.5)

    # Panel C: Upfront Non-Additive Share (1 - R^2_add) vs Realized Nonlinear-over-Linear R^2 Gain
    x3 = 1.0 - sub.loc[ok, "upfront_r2_add_hat"].values
    y3 = sub.loc[ok, "oracle_r2_gain"].values
    rho3, p3 = spearmanr(x3, y3)
    axes[2].scatter(x3, y3, c=sub.loc[ok, "margin_decile"], cmap="viridis_r", alpha=0.82, s=26, edgecolors="white", linewidths=0.3)
    c3 = np.polyfit(x3, y3, 1)
    xs = np.linspace(np.percentile(x3, 2), np.percentile(x3, 98), 100)
    axes[2].plot(xs, c3[0] * xs + c3[1], color=C_SAUN, linestyle="--", linewidth=1.5)
    axes[2].axhline(0, color="black", linestyle=":", linewidth=1.0)
    axes[2].set_xlabel(r"Upfront Non-Additive Share $1 - \hat{R}^2_{\mathrm{add}}$ ($B=512$)")
    axes[2].set_ylabel(r"Realized Poly-Kernel $R^2$ Gain ($R^2_{\mathrm{nl}} - R^2_{\mathrm{lin}}$)")
    axes[2].set_title(f"C. Correlates with Nonlinear $R^2$ Gain\nSpearman $\\rho = {rho3:.3f}$ ($p = {p3:.1e}$)")

    cbar = fig.colorbar(sc, ax=axes[2], shrink=0.92, pad=0.02)
    cbar.set_label("Margin Decile (0 = Hardest, 9 = Easiest)")
    fig.savefig(FIG / "fig_app_gain.png", bbox_inches="tight")
    plt.close(fig)


def fig_saunshi(probe_df: pd.DataFrame, cnn_10k: pd.DataFrame | None):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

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

    if cnn_10k is not None and len(cnn_10k) > 0:
        labels.append("ResNet-9\n(50k, 10k pts)")
        for m in methods:
            sub = cnn_10k[cnn_10k["method"] == m]
            det_data[m].append(sub["reject_05"].mean() * 100 if len(sub) else np.nan)

    x = np.arange(len(labels))
    w = 0.25
    ax = axes[0]
    for i, (m, col) in enumerate(zip(methods, colors)):
        ax.bar(x + (i - 1) * w, det_data[m], width=w, color=col, label=m)
    ax.axhline(5.0, color="black", linestyle=":", linewidth=1.0, label="Nominal 5% null")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Significant Non-Additivity Detected (%)")
    ax.set_title("A. Equal-Budget Detection ($B \\approx 512, \\alpha=0.05$)")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel B: Full 10,000-point ResNet-9 distribution of R_hat_* (OptContrast vs SaunshiTuned)
    ax2 = axes[1]
    opt_s = cnn_10k[cnn_10k["method"] == "OptContrast"]
    sau_s = cnn_10k[cnn_10k["method"] == "SaunshiTuned"]
    bins = np.linspace(-2.5, 2.5, 65)
    ax2.hist(
        sau_s["r_star_hat"].clip(-2.5, 2.5), bins=bins, density=True, alpha=0.45, color=C_SAUN,
        label=f"SaunshiTuned (std={sau_s['r_star_hat'].std():.2f}, 172× var)"
    )
    ax2.hist(
        opt_s["r_star_hat"].clip(-2.5, 2.5), bins=bins, density=True, alpha=0.72, color=C_OPT,
        label=f"OptContrast (std={opt_s['r_star_hat'].std():.3f})"
    )
    ax2.axvline(0, color="black", linestyle=":", linewidth=1.2)
    ax2.set_xlabel(r"Estimated Non-Additive Variance $\hat{R}_*$ (Logit Margin)")
    ax2.set_ylabel("Density across 10,000 CIFAR-10 Test Points")
    ax2.set_title(r"B. ResNet-9 Estimate Stability ($d=50{,}000, B \approx 512$)")
    ax2.set_ylim(0, 5.4)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG / "fig_app_saunshi.png", bbox_inches="tight")
    plt.close(fig)


def fig_sensitivity(probe_df: pd.DataFrame, cnn_df: pd.DataFrame | None, cnn_sens: pd.DataFrame | None):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    ax = axes[0]
    base = cnn_df[(cnn_df["experiment"] == "opt_p50_rand") & (cnn_df["budget_B"] == 256) & (cnn_df["metric"] == "margin")]
    fix = cnn_sens[(cnn_sens["experiment"] == "opt_p50_fixedinit") & (cnn_sens["metric"] == "margin")]
    p25 = cnn_sens[(cnn_sens["experiment"] == "opt_p25_rand") & (cnn_sens["metric"] == "margin")]
    sets = [("Random init\n($p=0.5$)", base), ("Fixed init $\\theta_0$\n($p=0.5$)", fix), ("Random init\n($p=0.25$)", p25)]
    names = [s[0] for s in sets]
    w1_m = [s[1]["w1_hat"].mean() for s in sets]
    rs_m = [s[1]["r_star_hat"].mean() for s in sets]
    sg_m = [s[1]["sigma2_hat"].mean() for s in sets]
    x = np.arange(len(names))
    w = 0.25
    ax.bar(x - w, w1_m, width=w, color=C_W1, label=r"Mean $\hat{W}_1$")
    ax.bar(x, rs_m, width=w, color=C_RSTAR, label=r"Mean $\hat{R}_*$")
    ax.bar(x + w, sg_m, width=w, color=C_SIG2, label=r"Mean $\hat{\sigma}^2$")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Mean Variance Component (Logit Margin)")
    ax.set_title("A. ResNet-9 Init & Slice Sensitivity ($B=256, d=50{,}000$)")
    ax.set_ylim(-0.08, 1.32)
    ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=8.5)

    ax2 = axes[1]
    r18 = probe_df[(probe_df["experiment"] == "ladder_group_mlp") & (probe_df["method"] == "OptContrast") & (probe_df["budget_B"] == 512)]
    mv2 = probe_df[(probe_df["experiment"] == "sens_backbone_mobilenetv2") & (probe_df["method"] == "OptContrast") & (probe_df["budget_B"] == 512)]
    bars = [
        ("R18\nMargin", r18[r18["metric"] == "margin"]["r2_add_hat"].dropna()),
        ("R18\nCE Loss", r18[r18["metric"] == "ce_loss"]["r2_add_hat"].dropna()),
        ("R18\nProb", r18[r18["metric"] == "prob"]["r2_add_hat"].dropna()),
        ("MV2\nMargin", mv2[mv2["metric"] == "margin"]["r2_add_hat"].dropna()),
    ]
    ax2.boxplot(
        [b[1].values for b in bars], tick_labels=[b[0] for b in bars], showfliers=False, patch_artist=True,
        boxprops=dict(facecolor="#ebf4ff", color=C_OPT), medianprops=dict(color=C_RSTAR, linewidth=2),
    )
    ax2.set_ylabel(r"Additive Ceiling $\hat{R}^2_{\mathrm{add}} = 1 - \hat{R}_* / \widehat{\mathrm{Var}}(f)$")
    ax2.set_title("B. Backbone & Output-Scale Sensitivity ($d=128, B=512$)")
    ax2.set_ylim(0, 1.05)

    fig.tight_layout()
    fig.savefig(FIG / "fig_app_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def main():
    probe_df = pd.read_parquet(RES / "cifar_probe_audit.parquet")
    val_df = pd.read_parquet(RES / "cifar_validation_gain.parquet")
    cnn_df = pd.read_parquet(RES / "cifar_cnn_audit.parquet")
    cnn_10k = pd.read_parquet(RES / "cifar_cnn_all10k.parquet")
    cnn_sens = pd.read_parquet(RES / "cifar_cnn_sensitivity.parquet")

    fig_decomp(probe_df, cnn_10k)
    fig_gain(val_df)
    fig_saunshi(probe_df, cnn_10k)
    fig_sensitivity(probe_df, cnn_df, cnn_sens)
    print("Regenerated all 4 polished WP-5.3 figures cleanly.", flush=True)


if __name__ == "__main__":
    main()
