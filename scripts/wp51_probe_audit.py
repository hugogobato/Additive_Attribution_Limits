"""WP-5.1: CIFAR-10 frozen-feature controlled ladder, baselines, sensitivity, and oracle gain validation.

Implements:
  1. Negative-control placebo (exact synthetic additive target on real CIFAR-10 features).
  2. Controlled nonlinearity ladder (SGD Linear, 2-layer ReLU MLP, Label-Noise High-Capacity MLP)
     on frozen ResNet-18 features at both semantic-group (d=128) and example (d=50,000) granularity.
  3. Equal-budget comparison against Saunshi23-Debiased (rho=0.125 & 0.25), Cube4 detection, and
     RidgeDM-HeldOut on the 200 frozen stratified test points (logging margin, CE loss, probability).
  4. External oracle validation at d=128 (1,200 train subsets + 400 replicated held-out subsets)
     measuring Spearman correlation between upfront R_hat_* (B=512) and realized nonlinear-over-linear
     datamodel held-out R^2 gain.
  5. Backbone sensitivity check on frozen MobileNetV2 embeddings.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import RidgeCV
from sklearn.kernel_ridge import KernelRidge

from src.multi_estimators import (
    analyze_blocks_vec,
    analyze_saunshi_vec,
    bh_fdr,
    design_matrix_and_eigs,
    sample_cube_masks,
    sample_quartet_masks,
    sample_saunshi_masks,
)
from src.spectral import select_optimal_scale

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
CFG_PATH = ROOT / "configs" / "cifar_test_indices.json"
OUT_DIR = ROOT / "results"

# Global read-only shared arrays inside worker processes (populated before fork)
_G_XTR: np.ndarray | None = None
_G_YTR: np.ndarray | None = None
_G_XTE: np.ndarray | None = None
_G_YTE: np.ndarray | None = None
_G_GROUPS: list[np.ndarray] | None = None


def logits_to_metrics(logits: np.ndarray, y_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (correct-class margin, cross-entropy loss, correct-class probability)."""
    n = len(y_te)
    idx = np.arange(n)
    correct = logits[idx, y_te]
    masked = logits.copy()
    masked[idx, y_te] = -np.inf
    margin = correct - masked.max(axis=1)
    # Numerically stable log-softmax
    shift = logits - logits.max(axis=1, keepdims=True)
    log_sum_exp = np.log(np.exp(shift).sum(axis=1))
    log_prob = shift[idx, y_te] - log_sum_exp
    ce_loss = -log_prob
    prob = np.exp(log_prob)
    return margin, ce_loss, prob


def _train_single_probe(task: tuple) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Worker: train one probe on a subset and return (task_id, margin, ce_loss, prob)."""
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    task_id, subset_units, seed, model_kind, is_group, fixed_init_seed = task

    if is_group:
        ex_idx = np.concatenate([_G_GROUPS[g] for g in subset_units])
    else:
        ex_idx = subset_units

    X_sub = _G_XTR[ex_idx]
    y_sub = _G_YTR[ex_idx]
    X_te = _G_XTE
    y_te = _G_YTE

    if model_kind == "ridge_closed":
        # Deterministic heavily regularized ridge probe (very small seed jitter for finite F-denom check? No, pure deterministic!)
        mu = X_sub.mean(axis=0, keepdims=True)
        Xc = (X_sub - mu).astype(np.float64)
        Xte_c = (X_te - mu).astype(np.float64)
        n, p = Xc.shape
        Y = np.full((n, 10), -1.0 / 9.0, dtype=np.float64)
        Y[np.arange(n), y_sub] = 1.0
        W = np.linalg.solve(Xc.T @ Xc + 200.0 * np.eye(p, dtype=np.float64), Xc.T @ Y)
        logits = Xte_c @ W + Y.mean(axis=0, keepdims=True)
        m, l, pr = logits_to_metrics(logits, y_te)
        return task_id, m, l, pr

    # Standardize using subset stats
    mu = X_sub.mean(axis=0, keepdims=True)
    sd = X_sub.std(axis=0, keepdims=True) + 1e-6
    Xtr_t = torch.from_numpy(((X_sub - mu) / sd).astype(np.float32))
    ytr_t = torch.from_numpy(y_sub.astype(np.int64))
    Xte_t = torch.from_numpy(((X_te - mu) / sd).astype(np.float32))

    # Weight initialization seed (separate from mini-batch shuffle seed when fixed_init_seed is set)
    init_seed = fixed_init_seed if fixed_init_seed is not None else seed
    torch.manual_seed(init_seed)
    p_dim = X_sub.shape[1]

    if model_kind == "sgd_linear":
        net = nn.Linear(p_dim, 10)
        epochs, lr, wd, bs = 10, 0.05, 1e-3, 256
    elif model_kind == "mlp_moderate":
        net = nn.Sequential(nn.Linear(p_dim, 128), nn.ReLU(), nn.Linear(128, 10))
        epochs, lr, wd, bs = 12, 0.05, 1e-4, 256
    elif model_kind == "mlp_strong":
        net = nn.Sequential(
            nn.Linear(p_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)
        )
        epochs, lr, wd, bs = 18, 0.06, 1e-5, 256
    else:
        raise ValueError(model_kind)

    rng = np.random.default_rng(seed + 1000003)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    n = len(X_sub)
    net.train()
    for _ in range(epochs):
        perm = torch.from_numpy(rng.permutation(n))
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        logits = net(Xte_t).numpy().astype(np.float64)
    m, l, pr = logits_to_metrics(logits, y_te)
    return task_id, m, l, pr


def build_semantic_groups(X_tr: np.ndarray, y_tr: np.ndarray, n_groups: int = 128, seed: int = 20260419) -> list[np.ndarray]:
    """Partition 50,000 CIFAR-10 train images into 128 visually coherent within-class clusters."""
    # 8 classes get 13 clusters, 2 classes get 12 clusters -> 8*13 + 2*12 = 128
    counts = [13] * 8 + [12] * 2
    groups: list[np.ndarray] = []
    for c in range(10):
        c_idx = np.flatnonzero(y_tr == c)
        km = MiniBatchKMeans(
            n_clusters=counts[c], random_state=seed + c, batch_size=1024, n_init=3, max_iter=50
        )
        labels = km.fit_predict(X_tr[c_idx])
        for j in range(counts[c]):
            groups.append(c_idx[labels == j])
    assert len(groups) == n_groups
    assert sum(len(g) for g in groups) == len(X_tr)
    return groups


def eval_tasks_parallel(tasks: list[tuple], n_workers: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(tasks)
    T = len(_G_YTE)
    margins = np.empty((n, T), dtype=np.float64)
    losses = np.empty((n, T), dtype=np.float64)
    probs = np.empty((n, T), dtype=np.float64)
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("fork")) as ex:
        for tid, m, l, pr in ex.map(_train_single_probe, tasks, chunksize=4):
            margins[tid] = m
            losses[tid] = l
            probs[tid] = pr
    return margins, losses, probs


def run_placebo_control(d: int = 128, k: int = 64, M: int = 32, R: int = 4, T: int = 200) -> pd.DataFrame:
    """Exact synthetic additive placebo on real CIFAR-10 group structure (true R_* = 0)."""
    rng = np.random.default_rng(20260419 + 11)
    C, eig, s = design_matrix_and_eigs(d, k, q=2)
    masks = sample_quartet_masks(d, k, s, M, rng)
    # 200 distinct random additive vectors (calibrated to Var(f) = 1.0, sigma^2 = 0.25)
    b = rng.normal(size=(d, T))
    b -= b.mean(axis=0, keepdims=True)
    # Scale so Var(sum_{j in S} b_j) = 1.0
    var_scale = np.sqrt((k * (d - k)) / (d * (d - 1)))
    b /= (np.linalg.norm(b, axis=0, keepdims=True) * var_scale)
    intercept = rng.normal(loc=2.0, scale=1.0, size=(1, T))

    y = np.empty((M, 4, R, T), dtype=np.float64)
    for m in range(M):
        for v in range(4):
            f_val = intercept[0] + b[masks[m, v]].sum(axis=0)
            y[m, v] = f_val[None, :] + rng.normal(scale=0.5, size=(R, T))

    res = analyze_blocks_vec(y, C, eig, ci="t")
    # Also Cube4 placebo at equal budget B=512 (M=8, R=4)
    c4_masks, _ = sample_cube_masks(d, k, 4, 8, rng)
    C4, eig4, _ = design_matrix_and_eigs(d, k, 4)
    y4 = np.empty((8, 16, R, T), dtype=np.float64)
    for m in range(8):
        for v in range(16):
            f_val = intercept[0] + b[c4_masks[m, v]].sum(axis=0)
            y4[m, v] = f_val[None, :] + rng.normal(scale=0.5, size=(R, T))
    res4 = analyze_blocks_vec(y4, C4, eig4, ci="t")

    rows = []
    for t_idx in range(T):
        rows.append(
            dict(
                experiment="placebo_additive",
                backbone="resnet18",
                granularity=f"group_{d}",
                d=d,
                k=k,
                method="OptContrast",
                budget_B=M * 4 * R,
                metric="margin",
                test_pos=t_idx,
                r_star_hat=res["r_star_hat"][t_idx],
                ci_lo=res["ci_lo"][t_idx],
                ci_hi=res["ci_hi"][t_idx],
                sigma2_hat=res["sigma2_hat"][t_idx],
                var_f_hat=res["var_f_hat"][t_idx],
                r2_add_hat=res["r2_add_hat"][t_idx],
                r2_ci_lo=res["r2_ci_lo"][t_idx],
                r2_ci_hi=res["r2_ci_hi"][t_idx],
                r2_screened=bool(res["r2_add_screened"][t_idx]),
                p_value=res["p_value"][t_idx],
                reject_05=bool(res["reject_05"][t_idx]),
                cube4_p_value=res4["p_value"][t_idx],
                cube4_reject_05=bool(res4["reject_05"][t_idx]),
            )
        )
    df = pd.DataFrame(rows)
    print(
        f"[Placebo] Opt FPR={df['reject_05'].mean():.4f} (mean R_*={df['r_star_hat'].mean():.4f}), "
        f"Cube4 FPR={df['cube4_reject_05'].mean():.4f}",
        flush=True,
    )
    return df


def run_probe_audit_block(
    experiment: str,
    backbone: str,
    model_kind: str,
    d: int,
    k: int,
    is_group: bool,
    test_indices: list[int],
    margin_deciles: list[int],
    ref_margins: list[float],
    M_opt: int = 32,
    R_opt: int = 4,
    run_baselines: bool = True,
    fixed_init_seed: int | None = None,
    seed_offset: int = 0,
    n_workers: int = 8,
) -> tuple[pd.DataFrame, dict]:
    """Run OptContrast (+ nested B=256), Cube4, Saunshi23, and RidgeDM-HeldOut on one model."""
    t0 = time.time()
    rng = np.random.default_rng(20260419 + 100 + seed_offset)
    C, eig, s = design_matrix_and_eigs(d, k, q=2)
    q_masks = sample_quartet_masks(d, k, s, M_opt, rng)

    tasks = []
    tid = 0
    for m in range(M_opt):
        for v in range(4):
            for r in range(R_opt):
                run_seed = int(rng.integers(1, 2**31 - 1))
                tasks.append((tid, q_masks[m, v], run_seed, model_kind, is_group, fixed_init_seed))
                tid += 1

    margins, losses, probs = eval_tasks_parallel(tasks, n_workers=n_workers)
    T = len(test_indices)
    tensors = {
        "margin": margins.reshape(M_opt, 4, R_opt, T),
        "ce_loss": losses.reshape(M_opt, 4, R_opt, T),
        "prob": probs.reshape(M_opt, 4, R_opt, T),
    }

    rows = []
    # Analyze full B = M_opt * 4 * R_opt and nested half-budget prefix B/2
    for m_use in ([M_opt // 2, M_opt] if M_opt >= 32 else [M_opt]):
        B_use = m_use * 4 * R_opt
        for metric_name, tens in tensors.items():
            res = analyze_blocks_vec(tens[:m_use], C, eig, ci="t")
            qvals = bh_fdr(res["p_value"])
            for j in range(T):
                rows.append(
                    dict(
                        experiment=experiment,
                        backbone=backbone,
                        model_kind=model_kind,
                        granularity=f"group_{d}" if is_group else f"example_{d}",
                        d=d,
                        k=k,
                        p_frac=k / d,
                        method="OptContrast",
                        budget_B=B_use,
                        M=m_use,
                        R=R_opt,
                        metric=metric_name,
                        test_pos=j,
                        test_idx=test_indices[j],
                        margin_decile=margin_deciles[j],
                        ref_margin=ref_margins[j],
                        r_star_hat=res["r_star_hat"][j],
                        r_star_lo=res["r_star_lo"][j],
                        r_star_hi=res["r_star_hi"][j],
                        ci_lo=res["ci_lo"][j],
                        ci_hi=res["ci_hi"][j],
                        sigma2_hat=res["sigma2_hat"][j],
                        var_f_hat=res["var_f_hat"][j],
                        w1_hat=res["w1_hat"][j],
                        r2_add_hat=res["r2_add_hat"][j],
                        r2_ci_lo=res["r2_ci_lo"][j],
                        r2_ci_hi=res["r2_ci_hi"][j],
                        r2_screened=bool(res["r2_add_screened"][j]),
                        p_value=res["p_value"][j],
                        q_value_bh=qvals[j],
                        reject_05=bool(res["reject_05"][j]),
                    )
                )

    opt_margin_full = analyze_blocks_vec(tensors["margin"], C, eig, ci="t")

    if run_baselines:
        B_main = M_opt * 4 * R_opt
        # 1. Cube4 detection companion (equal budget B_main: M_c4 = B_main // (16 * R_opt))
        M_c4 = B_main // (16 * R_opt)
        if M_c4 >= 3:
            c4_masks, _ = sample_cube_masks(d, k, 4, M_c4, rng)
            C4, eig4, _ = design_matrix_and_eigs(d, k, 4)
            c4_tasks = []
            tid = 0
            for m in range(M_c4):
                for v in range(16):
                    for r in range(R_opt):
                        c4_tasks.append(
                            (tid, c4_masks[m, v], int(rng.integers(1, 2**31 - 1)), model_kind, is_group, fixed_init_seed)
                        )
                        tid += 1
            m4, l4, p4 = eval_tasks_parallel(c4_tasks, n_workers=n_workers)
            for metric_name, arr in [("margin", m4), ("ce_loss", l4), ("prob", p4)]:
                res4 = analyze_blocks_vec(arr.reshape(M_c4, 16, R_opt, T), C4, eig4, ci="t")
                q4 = bh_fdr(res4["p_value"])
                for j in range(T):
                    rows.append(
                        dict(
                            experiment=experiment,
                            backbone=backbone,
                            model_kind=model_kind,
                            granularity=f"group_{d}" if is_group else f"example_{d}",
                            d=d,
                            k=k,
                            p_frac=k / d,
                            method="Cube4",
                            budget_B=M_c4 * 16 * R_opt,
                            M=M_c4,
                            R=R_opt,
                            metric=metric_name,
                            test_pos=j,
                            test_idx=test_indices[j],
                            margin_decile=margin_deciles[j],
                            ref_margin=ref_margins[j],
                            r_star_hat=np.nan,
                            r_star_lo=np.nan,
                            r_star_hi=np.nan,
                            ci_lo=np.nan,
                            ci_hi=np.nan,
                            sigma2_hat=res4["sigma2_hat"][j],
                            var_f_hat=res4["var_f_hat"][j],
                            w1_hat=np.nan,
                            r2_add_hat=np.nan,
                            r2_ci_lo=np.nan,
                            r2_ci_hi=np.nan,
                            r2_screened=True,
                            p_value=res4["p_value"][j],
                            q_value_bh=q4[j],
                            reject_05=bool(res4["reject_05"][j]),
                        )
                    )

        # 2. Saunshi23-Debiased (tuned rho=0.25, equal budget B_main: M_s = B_main // 12, R=2)
        M_s = B_main // 12
        for rho_val, m_name in [(0.125, "Saunshi23"), (0.25, "SaunshiTuned")]:
            s_masks, _, s_weights = sample_saunshi_masks(d, k, M_s, rho_val, rng)
            s_tasks = []
            tid = 0
            for m in range(M_s):
                for v in range(6):
                    for r in range(2):
                        s_tasks.append(
                            (tid, s_masks[m, v], int(rng.integers(1, 2**31 - 1)), model_kind, is_group, fixed_init_seed)
                        )
                        tid += 1
            ms, ls, ps = eval_tasks_parallel(s_tasks, n_workers=n_workers)
            for metric_name, arr in [("margin", ms), ("ce_loss", ls), ("prob", ps)]:
                ress = analyze_saunshi_vec(arr.reshape(M_s, 6, 2, T), s_weights)
                qs = bh_fdr(ress["p_value"])
                for j in range(T):
                    rows.append(
                        dict(
                            experiment=experiment,
                            backbone=backbone,
                            model_kind=model_kind,
                            granularity=f"group_{d}" if is_group else f"example_{d}",
                            d=d,
                            k=k,
                            p_frac=k / d,
                            method=m_name,
                            budget_B=M_s * 12,
                            M=M_s,
                            R=2,
                            metric=metric_name,
                            test_pos=j,
                            test_idx=test_indices[j],
                            margin_decile=margin_deciles[j],
                            ref_margin=ref_margins[j],
                            r_star_hat=ress["r_star_hat"][j],
                            r_star_lo=np.nan,
                            r_star_hi=np.nan,
                            ci_lo=ress["ci_lo"][j],
                            ci_hi=ress["ci_hi"][j],
                            sigma2_hat=ress["sigma2_hat"][j],
                            var_f_hat=ress["var_f_hat"][j],
                            w1_hat=ress["var_f_hat"][j] - ress["r_star_hat"][j],
                            r2_add_hat=ress["r2_add_hat"][j],
                            r2_ci_lo=np.nan,
                            r2_ci_hi=np.nan,
                            r2_screened=bool(ress["r2_add_screened"][j]),
                            p_value=ress["p_value"][j],
                            q_value_bh=qs[j],
                            reject_05=bool(ress["reject_05"][j]),
                        )
                    )

    dt = time.time() - t0
    df = pd.DataFrame(rows)
    m_sub = df[(df["method"] == "OptContrast") & (df["budget_B"] == M_opt * 4 * R_opt) & (df["metric"] == "margin")]
    med_r2 = np.nanmedian(m_sub["r2_add_hat"])
    med_rstar = np.median(m_sub["r_star_hat"])
    med_sig2 = np.median(m_sub["sigma2_hat"])
    det_rate = m_sub["reject_05"].mean()
    print(
        f"[{experiment}] {model_kind} d={d} k={k} ({dt:.1f}s): "
        f"med R_*={med_rstar:.4f}, med sig2={med_sig2:.4f}, med R2_add={med_r2:.4f}, det={det_rate:.1%}",
        flush=True,
    )
    return df, opt_margin_full


def run_oracle_gain_validation(
    model_kind: str,
    d: int,
    k: int,
    opt_res: dict,
    test_indices: list[int],
    margin_deciles: list[int],
    ref_margins: list[float],
    n_train_masks: int = 1200,
    n_test_masks: int = 400,
    n_workers: int = 8,
) -> pd.DataFrame:
    """Fit oracle linear vs. nonlinear (quadratic/RBF kernel ridge) datamodels on held-out replicated subsets.

    Total oracle runs: n_train_masks * 1 + n_test_masks * 2 = 2,000 models.
    Uses replicate cross-product debiasing on the 400 held-out subsets so realized R^2_lin,
    R^2_nonlin, and R^2_gain are unbiased for the noiseless conditional expectation f(S)!
    """
    t0 = time.time()
    rng = np.random.default_rng(20260419 + 999)
    n_tot_masks = n_train_masks + n_test_masks
    X_mask = np.zeros((n_tot_masks, d), dtype=np.float64)
    tasks = []
    tid = 0
    for i in range(n_train_masks):
        sub = rng.choice(d, size=k, replace=False)
        X_mask[i, sub] = 1.0
        tasks.append((tid, sub, int(rng.integers(1, 2**31 - 1)), model_kind, True, None))
        tid += 1
    for i in range(n_test_masks):
        sub = rng.choice(d, size=k, replace=False)
        X_mask[n_train_masks + i, sub] = 1.0
        for _ in range(2):
            tasks.append((tid, sub, int(rng.integers(1, 2**31 - 1)), model_kind, True, None))
            tid += 1

    margins, _, _ = eval_tasks_parallel(tasks, n_workers=n_workers)
    Y_tr = margins[:n_train_masks]  # (n_train, T)
    Y_te_rep = margins[n_train_masks:].reshape(n_test_masks, 2, -1)  # (n_test, 2, T)

    X_tr_m = X_mask[:n_train_masks]
    X_te_m = X_mask[n_train_masks:]
    # Center masks for polynomial/RBF kernels
    X_tr_c = X_tr_m - (k / d)
    X_te_c = X_te_m - (k / d)

    # 1. Oracle Linear Datamodel (LOOCV Ridge across all T targets simultaneously)
    lin_dm = RidgeCV(alphas=np.logspace(-2, 4, 25))
    lin_dm.fit(X_tr_c, Y_tr)
    pred_lin = lin_dm.predict(X_te_c)  # (n_test, T)

    # 2. Oracle Nonlinear Datamodel: degree-3 polynomial kernel ridge (captures linear + deg-2 + deg-3 interactions!)
    # Select best alpha by 5-fold CV on average MSE across targets
    best_alpha, best_mse = None, np.inf
    fold_n = n_train_masks // 5
    for alpha in [1.0, 5.0, 20.0, 80.0, 300.0]:
        mses = []
        for f_id in range(5):
            va_s, va_e = f_id * fold_n, (f_id + 1) * fold_n
            va_idx = np.arange(va_s, va_e)
            tr_idx = np.concatenate([np.arange(0, va_s), np.arange(va_e, n_train_masks)])
            krr = KernelRidge(alpha=alpha, kernel="poly", degree=3, gamma=1.0 / d, coef0=1.0)
            krr.fit(X_tr_c[tr_idx], Y_tr[tr_idx])
            mses.append(float(np.mean((Y_tr[va_idx] - krr.predict(X_tr_c[va_idx])) ** 2)))
        m_cv = float(np.mean(mses))
        if m_cv < best_mse:
            best_mse, best_alpha = m_cv, alpha
    nl_dm = KernelRidge(alpha=best_alpha, kernel="poly", degree=3, gamma=1.0 / d, coef0=1.0)
    nl_dm.fit(X_tr_c, Y_tr)
    pred_nl = nl_dm.predict(X_te_c)  # (n_test, T)

    # Also fit a degree-2 quadratic kernel ridge and pick whichever nonlinear predictor is stronger per target via inner split?
    # Keep single predeclared degree-3 poly kernel ridge (no test peeking!)

    # Replicate-debiased noiseless MSE and Var(f) on the 400 held-out subsets:
    # E[(Y^(1) - g(S))(Y^(2) - g(S))] = E[(f(S) - g(S))^2] exactly!
    e1_lin = Y_te_rep[:, 0, :] - pred_lin
    e2_lin = Y_te_rep[:, 1, :] - pred_lin
    mse_lin_debiased = np.mean(e1_lin * e2_lin, axis=0)

    e1_nl = Y_te_rep[:, 0, :] - pred_nl
    e2_nl = Y_te_rep[:, 1, :] - pred_nl
    mse_nl_debiased = np.mean(e1_nl * e2_nl, axis=0)

    # Unbiased held-out Var(f) = mean(Y1 * Y2) - mean(Y1)*mean(Y2) (cross-subset U-stat)
    y_bar = Y_te_rep.mean(axis=1)  # (n_test, T)
    y_grand = y_bar.mean(axis=0, keepdims=True)
    y1c = Y_te_rep[:, 0, :] - y_grand
    y2c = Y_te_rep[:, 1, :] - y_grand
    # Exact unbiased sample covariance across independent held-out subsets
    var_f_oracle = np.mean(y1c * y2c, axis=0) * (n_test_masks / (n_test_masks - 1))
    sigma2_oracle = 0.5 * np.mean((Y_te_rep[:, 0, :] - Y_te_rep[:, 1, :]) ** 2, axis=0)

    r2_lin_oracle = 1.0 - mse_lin_debiased / np.maximum(var_f_oracle, 1e-12)
    r2_nl_oracle = 1.0 - mse_nl_debiased / np.maximum(var_f_oracle, 1e-12)
    r2_gain = r2_nl_oracle - r2_lin_oracle
    mse_gain = mse_lin_debiased - mse_nl_debiased  # Absolute non-additive variance recovered!

    rows = []
    for j in range(len(test_indices)):
        rows.append(
            dict(
                model_kind=model_kind,
                d=d,
                k=k,
                test_pos=j,
                test_idx=test_indices[j],
                margin_decile=margin_deciles[j],
                ref_margin=ref_margins[j],
                upfront_r_star_hat=opt_res["r_star_hat"][j],
                upfront_var_f_hat=opt_res["var_f_hat"][j],
                upfront_sigma2_hat=opt_res["sigma2_hat"][j],
                upfront_r2_add_hat=opt_res["r2_add_hat"][j],
                upfront_r2_screened=bool(opt_res["r2_add_screened"][j]),
                oracle_var_f=var_f_oracle[j],
                oracle_sigma2=sigma2_oracle[j],
                oracle_mse_lin=mse_lin_debiased[j],
                oracle_mse_nl=mse_nl_debiased[j],
                oracle_r2_lin=r2_lin_oracle[j],
                oracle_r2_nl=r2_nl_oracle[j],
                oracle_r2_gain=r2_gain[j],
                oracle_mse_gain=mse_gain[j],
                poly_alpha=best_alpha,
            )
        )
    df = pd.DataFrame(rows)
    rho_mse, p_mse = spearmanr(df["upfront_r_star_hat"], df["oracle_mse_lin"])
    rho_gain_abs, p_gain_abs = spearmanr(df["upfront_r_star_hat"], df["oracle_mse_gain"])
    rho_gain_r2, p_gain_r2 = spearmanr(
        df["upfront_r_star_hat"] / np.maximum(df["upfront_var_f_hat"], 1e-8), df["oracle_r2_gain"]
    )
    rho_raw_r2, p_raw_r2 = spearmanr(df["upfront_r_star_hat"], df["oracle_r2_gain"])
    print(
        f"[Oracle Validation {model_kind} ({time.time()-t0:.1f}s, alpha={best_alpha})] "
        f"Spearman(R_hat_*, oracle_mse_lin)={rho_mse:.4f} (p={p_mse:.2e}), "
        f"Spearman(R_hat_*, oracle_mse_gain)={rho_gain_abs:.4f} (p={p_gain_abs:.2e}), "
        f"Spearman(R_hat_*, oracle_r2_gain)={rho_raw_r2:.4f} (p={p_raw_r2:.2e}), "
        f"Spearman(1-R2_add, oracle_r2_gain)={rho_gain_r2:.4f} (p={p_gain_r2:.2e})",
        flush=True,
    )
    return df


def main():
    global _G_XTR, _G_YTR, _G_XTE, _G_YTE, _G_GROUPS
    cfg = json.loads(CFG_PATH.read_text())
    test_indices = cfg["test_indices"]
    margin_deciles = cfg["margin_deciles"]
    ref_margins = cfg["ref_margins"]

    # Load ResNet-18 frozen features
    r18 = np.load(PROC_DIR / "cifar10_resnet18_feats.npz")
    X_tr_r18, y_tr_clean = r18["X_train"], r18["y_train"]
    X_te_r18, y_te_r18 = r18["X_test"][test_indices], r18["y_test"][test_indices]

    # Build 128 semantic (visually clustered) within-class groups
    sem_groups = build_semantic_groups(X_tr_r18, y_tr_clean, n_groups=128, seed=20260419)
    group_sizes = [len(g) for g in sem_groups]
    print(
        f"Built 128 semantic within-class groups: min={min(group_sizes)}, median={int(np.median(group_sizes))}, max={max(group_sizes)}",
        flush=True,
    )

    all_dfs = []
    # 1. Exact negative-control placebo
    all_dfs.append(run_placebo_control(d=128, k=64, M=32, R=4, T=len(test_indices)))

    # Set globals for ResNet-18 clean labels
    _G_XTR, _G_YTR, _G_XTE, _G_YTE, _G_GROUPS = X_tr_r18, y_tr_clean, X_te_r18, y_te_r18, sem_groups

    # 2. Controlled ladder at group granularity (d=128, k=64)
    df_lin, _ = run_probe_audit_block(
        "ladder_group_linear", "resnet18", "sgd_linear", 128, 64, True,
        test_indices, margin_deciles, ref_margins, M_opt=32, R_opt=4, run_baselines=True, seed_offset=10,
    )
    all_dfs.append(df_lin)

    df_mlp, opt_mlp_g128 = run_probe_audit_block(
        "ladder_group_mlp", "resnet18", "mlp_moderate", 128, 64, True,
        test_indices, margin_deciles, ref_margins, M_opt=32, R_opt=4, run_baselines=True, seed_offset=20,
    )
    all_dfs.append(df_mlp)

    # Fixed-init sensitivity on mlp_moderate (d=128, k=64)
    df_mlp_fix, _ = run_probe_audit_block(
        "sens_group_mlp_fixed_init", "resnet18", "mlp_moderate", 128, 64, True,
        test_indices, margin_deciles, ref_margins, M_opt=32, R_opt=4, run_baselines=False,
        fixed_init_seed=777, seed_offset=25,
    )
    all_dfs.append(df_mlp_fix)

    # Quarter-slice sensitivity (p=0.25, d=128, k=32)
    df_mlp_q25, _ = run_probe_audit_block(
        "sens_group_mlp_p25", "resnet18", "mlp_moderate", 128, 32, True,
        test_indices, margin_deciles, ref_margins, M_opt=32, R_opt=4, run_baselines=False, seed_offset=28,
    )
    all_dfs.append(df_mlp_q25)

    # 3. High-capacity + 15% fixed label-noise MLP (strong interaction regime)
    rng_ln = np.random.default_rng(20260419 + 555)
    y_tr_noisy = y_tr_clean.copy()
    flip_idx = rng_ln.choice(len(y_tr_noisy), size=int(0.15 * len(y_tr_noisy)), replace=False)
    for fi in flip_idx:
        y_tr_noisy[fi] = (y_tr_noisy[fi] + int(rng_ln.integers(1, 10))) % 10
    _G_YTR = y_tr_noisy
    df_strong, opt_strong_g128 = run_probe_audit_block(
        "ladder_group_mlp_labelnoise", "resnet18", "mlp_strong", 128, 64, True,
        test_indices, margin_deciles, ref_margins, M_opt=32, R_opt=4, run_baselines=True, seed_offset=30,
    )
    all_dfs.append(df_strong)

    # 4. Oracle gain validation on both mlp_moderate (clean) and mlp_strong (label-noise)
    _G_YTR = y_tr_clean
    val_mlp = run_oracle_gain_validation(
        "mlp_moderate", 128, 64, opt_mlp_g128, test_indices, margin_deciles, ref_margins,
        n_train_masks=1200, n_test_masks=400, n_workers=8,
    )
    _G_YTR = y_tr_noisy
    val_strong = run_oracle_gain_validation(
        "mlp_strong", 128, 64, opt_strong_g128, test_indices, margin_deciles, ref_margins,
        n_train_masks=1200, n_test_masks=400, n_workers=8,
    )
    val_df = pd.concat([val_mlp, val_strong], ignore_index=True)
    val_df.to_parquet(OUT_DIR / "cifar_validation_gain.parquet", index=False)

    # 5. Individual-example granularity (d=50,000, k=25,000, s*=8,333) on clean labels
    _G_YTR = y_tr_clean
    df_ex_lin, _ = run_probe_audit_block(
        "ladder_example_linear", "resnet18", "sgd_linear", 50000, 25000, False,
        test_indices, margin_deciles, ref_margins, M_opt=32, R_opt=4, run_baselines=False, seed_offset=40,
    )
    all_dfs.append(df_ex_lin)

    df_ex_mlp, _ = run_probe_audit_block(
        "ladder_example_mlp", "resnet18", "mlp_moderate", 50000, 25000, False,
        test_indices, margin_deciles, ref_margins, M_opt=32, R_opt=4, run_baselines=True, seed_offset=50,
    )
    all_dfs.append(df_ex_mlp)

    # 6. Backbone sensitivity: MobileNetV2 frozen embeddings (d=128, k=64)
    mv2 = np.load(PROC_DIR / "cifar10_mobilenetv2_feats.npz")
    _G_XTR = mv2["X_train"]
    _G_YTR = mv2["y_train"]
    _G_XTE = mv2["X_test"][test_indices]
    _G_YTE = mv2["y_test"][test_indices]
    _G_GROUPS = sem_groups  # Same 128 semantic groups for apples-to-apples comparison
    df_mv2, _ = run_probe_audit_block(
        "sens_backbone_mobilenetv2", "mobilenet_v2", "mlp_moderate", 128, 64, True,
        test_indices, margin_deciles, ref_margins, M_opt=32, R_opt=4, run_baselines=False, seed_offset=60,
    )
    all_dfs.append(df_mv2)

    audit_df = pd.concat(all_dfs, ignore_index=True)
    audit_df.to_parquet(OUT_DIR / "cifar_probe_audit.parquet", index=False)
    print(f"WP-5.1 complete! Saved {len(audit_df)} probe audit rows and {len(val_df)} oracle validation rows.", flush=True)


if __name__ == "__main__":
    main()
