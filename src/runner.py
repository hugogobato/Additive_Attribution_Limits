"""Bounded smoke pilot. Run python -m src.runner --n-mc 20 --subset core4."""

import os

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
import math
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .dgps import make_dgp
from .estimators import METHODS, fit_and_test


def task_hash(task):
    encoded = json.dumps(task, sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "little")


class Counted:
    def __init__(self, oracle, budget):
        self.oracle, self.budget, self.calls = oracle, budget, 0

    def __call__(self, S, seed):
        if self.calls >= self.budget:
            raise RuntimeError("oracle budget exceeded")
        self.calls += 1
        return self.oracle(S, seed)


def _rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def core4():
    for family in ("diffuse2", "sparse2", "cubic", "threshold"):
        for method in METHODS:
            for R in (2, 4) if method == "OptContrast" else (2,):
                yield dict(
                    stage="pilot",
                    scenario=9 if family == "threshold" else 5,
                    family=family,
                    d=128,
                    k=64,
                    sigma2=0.25,
                    fraction=0.1,
                    budget=512 if method == "OLS-LOF" else 256,
                    method=method,
                    R=R,
                )


def _run_shard(job):
    task, n, master_seed, path = job
    model = make_dgp(
        **{
            key: task[key]
            for key in ("scenario", "family", "d", "k", "sigma2", "fraction")
        }
    )
    records = []
    with path.with_suffix(".tmp").open("w") as out:
        for rep in range(n):
            stream = task_hash(task)
            rng = np.random.default_rng(
                np.random.SeedSequence([master_seed, stream, rep])
            )
            oracle = Counted(model, task["budget"])
            start = time.perf_counter()
            res = fit_and_test(
                oracle,
                model.d,
                model.k,
                oracle.budget,
                rng,
                method=task["method"],
                R=task["R"],
            )
            elapsed = time.perf_counter() - start
            if (
                res["oracle_calls"] != oracle.calls
                or not 0 < oracle.calls <= oracle.budget
            ):
                raise RuntimeError("oracle counter mismatch")
            # Prediction-risk estimators and the biased control have no
            # additivity test. Keep that explicit rather than imputing p=1.
            test = task["method"] not in ("Ridge", "Lasso", "Unreplicated")
            if test and not 0 <= res["p_value"] <= 1:
                raise ValueError("invalid test result")
            row = dict(
                **task,
                master_seed=master_seed,
                task_hash=stream,
                rep_id=rep,
                actual_R=int(res["R"]),
                M=int(res["M"]),
                status=res["status"],
                oracle_calls=oracle.calls,
                r_star_true=model.R_star,
                r_star_hat=float(res["r_star_hat"]),
                test_available=test,
                p_value=float(res["p_value"]) if test else -1.0,
                reject_05=int(res["reject_05"]) if test else -1,
                seconds=elapsed,
                peak_rss_mib=_rss(),
            )
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            records.append(row)
    path.with_suffix(".tmp").replace(path)
    return records


def summarize(frame, n):
    if (
        frame.isna().any().any()
        or not np.isfinite(frame.select_dtypes("number")).all().all()
    ):
        raise RuntimeError("missing or nonfinite pilot field")
    tasks = list(core4())
    expected = {(task_hash(t), i) for t in tasks for i in range(n)}
    if (
        len(frame) != len(tasks) * n
        or set(zip(frame.task_hash, frame.rep_id)) != expected
    ):
        raise RuntimeError("incomplete or duplicate pilot")
    if (frame.oracle_calls > frame.budget).any():
        raise RuntimeError("overspend")
    summaries, required = [], []
    for (family, method, R), cell in frame.groupby(["family", "method", "R"]):
        squared = (cell.r_star_hat - cell.r_star_true) ** 2
        # Delta method for sqrt(mean squared error). Plug-in only,
        # no distribution-free relative precision under unbounded losses.
        need = math.ceil(squared.var(ddof=1) / (4 * 0.05**2 * squared.mean() ** 2))
        required.append(need)
        summaries.append(
            dict(
                family=family,
                method=method,
                R=int(R),
                max_calls=int(cell.oracle_calls.max()),
                budget=int(cell.budget.max()),
                rmse=math.sqrt(squared.mean()),
                rmse_n_plugin=need,
                seconds=float(cell.seconds.sum()),
                rejection_rate=float(cell.reject_05.mean())
                if cell.test_available.all()
                else None,
            )
        )
    return dict(
        rows=len(frame),
        n_pilot=n,
        N_MC_min_plugin=max(625, max(required)),
        n_power_at_80=400,
        n_power_worst_case=625,
        n_rmse_max_plugin=max(required),
        precision="Binomial SE <= .02 for every p at 625. Relative RMSE SE .05 uses "
        "sample variance of squared errors / (4 N MSE^2), pilot plug-in only.",
        unavailable="reject_05 = -1 and p_value = -1 for prediction risk and biased controls",
        cells=summaries,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-mc", type=int, default=20)
    parser.add_argument("--subset", choices=["core4"], default="core4")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.n_mc < 2 or args.workers < 1:
        parser.error("require >=2 replications and >=1 worker")
    config = yaml.safe_load(Path("configs/sim_prereg.yaml").read_text())
    seed = config["master_seed"]
    start = time.perf_counter()
    base = Path("results/shards/pilot")
    base.mkdir(parents=True, exist_ok=True)
    jobs = [(t, args.n_mc, seed, base / f"{task_hash(t):08x}.jsonl") for t in core4()]
    if args.workers == 1:
        rows = list(map(_run_shard, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_run_shard, jobs))
    data = pd.DataFrame([row for shard in rows for row in shard])
    dest = Path("results/pilot_smoke.parquet")
    data.to_parquet(dest, index=False)
    report = summarize(pd.read_parquet(dest), args.n_mc)
    report.update(
        wall_seconds=time.perf_counter() - start,
        workers=args.workers,
        peak_rss_mib=_rss(),
        peak_worker_mib=float(data.peak_rss_mib.max()),
        master_seed=seed,
        N_MC=config["rep_id_stop_exclusive"] - config["rep_id_start"],
    )
    Path("reports/pilot_timing.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print({k: v for k, v in report.items() if k != "cells"})


if __name__ == "__main__":
    main()
