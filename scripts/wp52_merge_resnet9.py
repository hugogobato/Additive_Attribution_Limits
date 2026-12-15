"""WP-5.2: Merge downloaded Colab ResNet-9 shards, verify completeness, and compute full audits.

Reads downloaded ``resnet9_shard_*.zip`` archives from ``data/resnet9_zips`` (or
``/home/hugo/Downloads``), validates block coverage and model accuracy, computes:
  1. Main audit (``opt_p50_rand``: B=512, M=32, R=4, d=50,000, k=25,000) across both the
     200 frozen stratified test points and all 10,000 CIFAR-10 test points (margin, ce_loss, prob),
     plus percentile-t bootstrap CIs on the 200 frozen points.
  2. Equal-budget ``SaunshiTuned`` (``saunshi_p50_rand``: B=504, M=42, R=2, rho=0.25).
  3. Fast detection companion ``Cube4`` (``cube4_p50_rand``: B=512, M=8, R=4).
  4. Sensitivity analyses: fixed initialization (``opt_p50_fixedinit``) and quarter slice
     (``opt_p25_rand``).
Saves ``results/cifar_cnn_audit.parquet``, ``results/cifar_cnn_all10k.parquet``, and
``results/cifar_cnn_sensitivity.parquet``.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.multi_estimators import (
    analyze_blocks_vec,
    analyze_saunshi_vec,
    bh_fdr,
    design_matrix_and_eigs,
)

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = Path("/home/hugo/Downloads")
ZIP_DIR = ROOT / "data" / "resnet9_zips"
CFG_PATH = ROOT / "configs" / "cifar_test_indices.json"
OUT_DIR = ROOT / "results"

EXPECTED_SHARDS = [
    ("01", "opt_p50_rand", 0, 8),
    ("02", "opt_p50_rand", 8, 16),
    ("03", "opt_p50_rand", 16, 24),
    ("04", "opt_p50_rand", 24, 32),
    ("05", "saunshi_p50_rand", 0, 11),
    ("06", "saunshi_p50_rand", 11, 22),
    ("07", "saunshi_p50_rand", 22, 32),
    ("08", "saunshi_p50_rand", 32, 42),
    ("09", "opt_p50_fixedinit", 0, 8),
    ("10", "opt_p50_fixedinit", 8, 16),
    ("11", "opt_p25_rand", 0, 8),
    ("12", "opt_p25_rand", 8, 16),
    ("13", "cube4_p50_rand", 0, 2),
    ("14", "cube4_p50_rand", 2, 4),
    ("15", "cube4_p50_rand", 4, 6),
    ("16", "cube4_p50_rand", 6, 8),
]


def collect_zips() -> dict[str, Path]:
    ZIP_DIR.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    for sid, exp, b0, b1 in EXPECTED_SHARDS:
        fname = f"resnet9_shard_{sid}_{exp}_{b0}_{b1}.zip"
        dest = ZIP_DIR / fname
        src = DOWNLOADS / fname
        if src.exists() and (not dest.exists() or src.stat().st_size > dest.stat().st_size):
            shutil.copy2(src, dest)
        if dest.exists() and dest.stat().st_size > 1024:
            found[sid] = dest
    return found


def load_experiment_tensors(exp_name: str, found: dict[str, Path]) -> tuple[dict[str, np.ndarray], np.ndarray, dict] | None:
    shards = [(sid, b0, b1) for sid, exp, b0, b1 in EXPECTED_SHARDS if exp == exp_name]
    present = [(sid, b0, b1) for sid, b0, b1 in shards if sid in found]
    if not present:
        return None
    if len(present) < len(shards):
        print(f"WARNING: {exp_name} has {len(present)}/{len(shards)} shards!", flush=True)

    margins_parts, ce_parts, prob_parts, acc_parts = [], [], [], []
    meta = None
    for sid, b0, b1 in sorted(present, key=lambda x: x[1]):
        with zipfile.ZipFile(found[sid], "r") as zf:
            npz_names = [n for n in zf.namelist() if n.endswith(".npz")]
            if not npz_names:
                raise RuntimeError(f"No .npz inside {found[sid]}")
            with zf.open(npz_names[0]) as fh:
                data = np.load(fh)
                assert int(data["block_start"]) == b0 and int(data["block_end"]) == b1
                margins_parts.append(data["margins"].astype(np.float64))
                ce_parts.append(data["ce_losses"].astype(np.float64))
                prob_parts.append(data["probs"].astype(np.float64))
                acc_parts.append(data["accs"].astype(np.float64))
                meta = json.loads(str(data["meta_json"]))

    tensors = dict(
        margin=np.concatenate(margins_parts, axis=0),
        ce_loss=np.concatenate(ce_parts, axis=0),
        prob=np.concatenate(prob_parts, axis=0),
    )
    accs = np.concatenate(acc_parts, axis=0)
    print(
        f"[{exp_name}] loaded shape={tensors['margin'].shape} ({len(present)}/{len(shards)} shards) | "
        f"test acc mean={accs.mean():.4f} (min={accs.min():.4f}, max={accs.max():.4f})",
        flush=True,
    )
    return tensors, accs, meta


def main():
    found = collect_zips()
    print(f"Found {len(found)}/{len(EXPECTED_SHARDS)} ResNet-9 shard archives.", flush=True)
    if not found:
        return

    cfg = json.loads(CFG_PATH.read_text())
    test_indices = np.array(cfg["test_indices"], dtype=int)
    margin_deciles = np.array(cfg["margin_deciles"], dtype=int)
    ref_margins = np.array(cfg["ref_margins"], dtype=float)

    audit_rows = []
    sens_rows = []
    all10k_rows = []

    # 1. Main OptContrast (p=0.5, random init)
    loaded_opt = load_experiment_tensors("opt_p50_rand", found)
    if loaded_opt is not None:
        tens, accs, meta = loaded_opt
        d, k, s = meta["d"], meta["k"], meta["s"]
        M_tot, V, R, T_all = tens["margin"].shape
        C, eig, _ = design_matrix_and_eigs(d, k, q=2, s=s)

        # Compute ResNet-9 mean margin across all 10,000 test points for clean decile stratification
        rn9_mean_margin = tens["margin"].mean(axis=(0, 1, 2))
        decile_edges = np.quantile(rn9_mean_margin, np.linspace(0, 1, 11))
        rn9_deciles_10k = np.clip(np.digitize(rn9_mean_margin, decile_edges[1:-1]), 0, 9)

        # Full 10,000-point audit on margin
        res_10k = analyze_blocks_vec(tens["margin"], C, eig, ci="t")
        q_10k = bh_fdr(res_10k["p_value"])
        for j in range(T_all):
            all10k_rows.append(
                dict(
                    experiment="opt_p50_rand",
                    method="OptContrast",
                    budget_B=M_tot * V * R,
                    test_idx=j,
                    rn9_mean_margin=rn9_mean_margin[j],
                    rn9_margin_decile=int(rn9_deciles_10k[j]),
                    r_star_hat=res_10k["r_star_hat"][j],
                    ci_lo=res_10k["ci_lo"][j],
                    ci_hi=res_10k["ci_hi"][j],
                    sigma2_hat=res_10k["sigma2_hat"][j],
                    var_f_hat=res_10k["var_f_hat"][j],
                    w1_hat=res_10k["w1_hat"][j],
                    r2_add_hat=res_10k["r2_add_hat"][j],
                    r2_ci_lo=res_10k["r2_ci_lo"][j],
                    r2_ci_hi=res_10k["r2_ci_hi"][j],
                    r2_screened=bool(res_10k["r2_add_screened"][j]),
                    p_value=res_10k["p_value"][j],
                    q_value_bh=q_10k[j],
                    reject_05=bool(res_10k["reject_05"][j]),
                )
            )

        # Detailed audit on 200 frozen test points across all 3 output metrics & nested B=256 / B=512
        rng_boot = np.random.default_rng(20260419)
        for m_use in ([M_tot // 2, M_tot] if M_tot >= 32 else [M_tot]):
            for metric_name in ("margin", "ce_loss", "prob"):
                sub_t = tens[metric_name][:m_use, :, :, test_indices]
                res = analyze_blocks_vec(sub_t, C, eig, ci="t")
                res_boot = analyze_blocks_vec(sub_t, C, eig, rng=rng_boot, ci="percentile-t", n_boot=1999)
                qv = bh_fdr(res["p_value"])
                for pos in range(len(test_indices)):
                    audit_rows.append(
                        dict(
                            experiment="opt_p50_rand",
                            method="OptContrast",
                            budget_B=m_use * V * R,
                            M=m_use,
                            R=R,
                            p_frac=k / d,
                            init_mode="random",
                            metric=metric_name,
                            test_pos=pos,
                            test_idx=int(test_indices[pos]),
                            ref_margin_decile=int(margin_deciles[pos]),
                            rn9_margin_decile=int(rn9_deciles_10k[test_indices[pos]]),
                            rn9_mean_margin=float(rn9_mean_margin[test_indices[pos]]),
                            ref_margin=float(ref_margins[pos]),
                            r_star_hat=res["r_star_hat"][pos],
                            r_star_lo=res["r_star_lo"][pos],
                            r_star_hi=res["r_star_hi"][pos],
                            ci_lo=res["ci_lo"][pos],
                            ci_hi=res["ci_hi"][pos],
                            boot_ci_lo=res_boot["ci_lo"][pos],
                            boot_ci_hi=res_boot["ci_hi"][pos],
                            sigma2_hat=res["sigma2_hat"][pos],
                            var_f_hat=res["var_f_hat"][pos],
                            w1_hat=res["w1_hat"][pos],
                            r2_add_hat=res["r2_add_hat"][pos],
                            r2_ci_lo=res["r2_ci_lo"][pos],
                            r2_ci_hi=res["r2_ci_hi"][pos],
                            r2_screened=bool(res["r2_add_screened"][pos]),
                            p_value=res["p_value"][pos],
                            q_value_bh=qv[pos],
                            reject_05=bool(res["reject_05"][pos]),
                            mean_model_acc=float(accs[:m_use].mean()),
                        )
                    )
    else:
        rn9_deciles_10k = np.zeros(10000, dtype=int)
        rn9_mean_margin = np.zeros(10000, dtype=float)

    # 2. Equal-budget SaunshiTuned (p=0.5, random init)
    loaded_saun = load_experiment_tensors("saunshi_p50_rand", found)
    if loaded_saun is not None:
        tens, accs, meta = loaded_saun
        M_tot, V, R, T_all = tens["margin"].shape
        weights = np.array(meta["weights"], dtype=float)
        # Full 10k margin comparison
        res_s10k = analyze_saunshi_vec(tens["margin"], weights)
        qs10k = bh_fdr(res_s10k["p_value"])
        for j in range(T_all):
            all10k_rows.append(
                dict(
                    experiment="saunshi_p50_rand",
                    method="SaunshiTuned",
                    budget_B=M_tot * V * R,
                    test_idx=j,
                    rn9_mean_margin=rn9_mean_margin[j],
                    rn9_margin_decile=int(rn9_deciles_10k[j]),
                    r_star_hat=res_s10k["r_star_hat"][j],
                    ci_lo=res_s10k["ci_lo"][j],
                    ci_hi=res_s10k["ci_hi"][j],
                    sigma2_hat=res_s10k["sigma2_hat"][j],
                    var_f_hat=res_s10k["var_f_hat"][j],
                    w1_hat=res_s10k["var_f_hat"][j] - res_s10k["r_star_hat"][j],
                    r2_add_hat=res_s10k["r2_add_hat"][j],
                    r2_ci_lo=np.nan,
                    r2_ci_hi=np.nan,
                    r2_screened=bool(res_s10k["r2_add_screened"][j]),
                    p_value=res_s10k["p_value"][j],
                    q_value_bh=qs10k[j],
                    reject_05=bool(res_s10k["reject_05"][j]),
                )
            )
        for metric_name in ("margin", "ce_loss", "prob"):
            ress = analyze_saunshi_vec(tens[metric_name][:, :, :, test_indices], weights)
            qv = bh_fdr(ress["p_value"])
            for pos in range(len(test_indices)):
                audit_rows.append(
                    dict(
                        experiment="saunshi_p50_rand",
                        method="SaunshiTuned",
                        budget_B=M_tot * V * R,
                        M=M_tot,
                        R=R,
                        p_frac=0.5,
                        init_mode="random",
                        metric=metric_name,
                        test_pos=pos,
                        test_idx=int(test_indices[pos]),
                        ref_margin_decile=int(margin_deciles[pos]),
                        rn9_margin_decile=int(rn9_deciles_10k[test_indices[pos]]),
                        rn9_mean_margin=float(rn9_mean_margin[test_indices[pos]]),
                        ref_margin=float(ref_margins[pos]),
                        r_star_hat=ress["r_star_hat"][pos],
                        r_star_lo=np.nan,
                        r_star_hi=np.nan,
                        ci_lo=ress["ci_lo"][pos],
                        ci_hi=ress["ci_hi"][pos],
                        boot_ci_lo=np.nan,
                        boot_ci_hi=np.nan,
                        sigma2_hat=ress["sigma2_hat"][pos],
                        var_f_hat=ress["var_f_hat"][pos],
                        w1_hat=ress["var_f_hat"][pos] - ress["r_star_hat"][pos],
                        r2_add_hat=ress["r2_add_hat"][pos],
                        r2_ci_lo=np.nan,
                        r2_ci_hi=np.nan,
                        r2_screened=bool(ress["r2_add_screened"][pos]),
                        p_value=ress["p_value"][pos],
                        q_value_bh=qv[pos],
                        reject_05=bool(ress["reject_05"][pos]),
                        mean_model_acc=float(accs.mean()),
                    )
                )

    # 3. Fast detection companion: Cube4 (p=0.5, random init)
    loaded_c4 = load_experiment_tensors("cube4_p50_rand", found)
    if loaded_c4 is not None:
        tens, accs, meta = loaded_c4
        M_tot, V, R, T_all = tens["margin"].shape
        C4, eig4, _ = design_matrix_and_eigs(meta["d"], meta["k"], q=4)
        res_c10k = analyze_blocks_vec(tens["margin"], C4, eig4, ci="t")
        qc10k = bh_fdr(res_c10k["p_value"])
        for j in range(T_all):
            all10k_rows.append(
                dict(
                    experiment="cube4_p50_rand",
                    method="Cube4",
                    budget_B=M_tot * V * R,
                    test_idx=j,
                    rn9_mean_margin=rn9_mean_margin[j],
                    rn9_margin_decile=int(rn9_deciles_10k[j]),
                    r_star_hat=np.nan,
                    ci_lo=np.nan,
                    ci_hi=np.nan,
                    sigma2_hat=res_c10k["sigma2_hat"][j],
                    var_f_hat=res_c10k["var_f_hat"][j],
                    w1_hat=np.nan,
                    r2_add_hat=np.nan,
                    r2_ci_lo=np.nan,
                    r2_ci_hi=np.nan,
                    r2_screened=True,
                    p_value=res_c10k["p_value"][j],
                    q_value_bh=qc10k[j],
                    reject_05=bool(res_c10k["reject_05"][j]),
                )
            )
        for metric_name in ("margin", "ce_loss", "prob"):
            res4 = analyze_blocks_vec(tens[metric_name][:, :, :, test_indices], C4, eig4, ci="t")
            qv = bh_fdr(res4["p_value"])
            for pos in range(len(test_indices)):
                audit_rows.append(
                    dict(
                        experiment="cube4_p50_rand",
                        method="Cube4",
                        budget_B=M_tot * V * R,
                        M=M_tot,
                        R=R,
                        p_frac=0.5,
                        init_mode="random",
                        metric=metric_name,
                        test_pos=pos,
                        test_idx=int(test_indices[pos]),
                        ref_margin_decile=int(margin_deciles[pos]),
                        rn9_margin_decile=int(rn9_deciles_10k[test_indices[pos]]),
                        rn9_mean_margin=float(rn9_mean_margin[test_indices[pos]]),
                        ref_margin=float(ref_margins[pos]),
                        r_star_hat=np.nan,
                        r_star_lo=np.nan,
                        r_star_hi=np.nan,
                        ci_lo=np.nan,
                        ci_hi=np.nan,
                        boot_ci_lo=np.nan,
                        boot_ci_hi=np.nan,
                        sigma2_hat=res4["sigma2_hat"][pos],
                        var_f_hat=res4["var_f_hat"][pos],
                        w1_hat=np.nan,
                        r2_add_hat=np.nan,
                        r2_ci_lo=np.nan,
                        r2_ci_hi=np.nan,
                        r2_screened=True,
                        p_value=res4["p_value"][pos],
                        q_value_bh=qv[pos],
                        reject_05=bool(res4["reject_05"][pos]),
                        mean_model_acc=float(accs.mean()),
                    )
                )

    # 4. Sensitivity analyses: fixed_init and p=0.25
    for exp_name, init_mode in [("opt_p50_fixedinit", "fixed"), ("opt_p25_rand", "random")]:
        loaded = load_experiment_tensors(exp_name, found)
        if loaded is None:
            continue
        tens, accs, meta = loaded
        d, k, s = meta["d"], meta["k"], meta["s"]
        M_tot, V, R, T_all = tens["margin"].shape
        C, eig, _ = design_matrix_and_eigs(d, k, q=2, s=s)
        for metric_name in ("margin", "ce_loss", "prob"):
            res = analyze_blocks_vec(tens[metric_name][:, :, :, test_indices], C, eig, ci="t")
            qv = bh_fdr(res["p_value"])
            for pos in range(len(test_indices)):
                sens_rows.append(
                    dict(
                        experiment=exp_name,
                        method="OptContrast",
                        budget_B=M_tot * V * R,
                        M=M_tot,
                        R=R,
                        p_frac=k / d,
                        init_mode=init_mode,
                        metric=metric_name,
                        test_pos=pos,
                        test_idx=int(test_indices[pos]),
                        ref_margin_decile=int(margin_deciles[pos]),
                        rn9_margin_decile=int(rn9_deciles_10k[test_indices[pos]]),
                        rn9_mean_margin=float(rn9_mean_margin[test_indices[pos]]),
                        r_star_hat=res["r_star_hat"][pos],
                        ci_lo=res["ci_lo"][pos],
                        ci_hi=res["ci_hi"][pos],
                        sigma2_hat=res["sigma2_hat"][pos],
                        var_f_hat=res["var_f_hat"][pos],
                        w1_hat=res["w1_hat"][pos],
                        r2_add_hat=res["r2_add_hat"][pos],
                        r2_ci_lo=res["r2_ci_lo"][pos],
                        r2_ci_hi=res["r2_ci_hi"][pos],
                        r2_screened=bool(res["r2_add_screened"][pos]),
                        p_value=res["p_value"][pos],
                        q_value_bh=qv[pos],
                        reject_05=bool(res["reject_05"][pos]),
                        mean_model_acc=float(accs.mean()),
                    )
                )

    pd.DataFrame(audit_rows).to_parquet(OUT_DIR / "cifar_cnn_audit.parquet", index=False)
    pd.DataFrame(all10k_rows).to_parquet(OUT_DIR / "cifar_cnn_all10k.parquet", index=False)
    pd.DataFrame(sens_rows).to_parquet(OUT_DIR / "cifar_cnn_sensitivity.parquet", index=False)
    print(
        f"Saved cifar_cnn_audit ({len(audit_rows)} rows), cifar_cnn_all10k ({len(all10k_rows)} rows), "
        f"cifar_cnn_sensitivity ({len(sens_rows)} rows).",
        flush=True,
    )


if __name__ == "__main__":
    main()
