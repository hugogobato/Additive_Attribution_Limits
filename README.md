# Additive attribution limits

**Decision on December 14, 2026** · Stop the proposed project at the simulation gate. The fixed quartet is effective, but the required twofold power advantage did not survive a distinct random-cube comparison.

Read the [decision and evidence](reports/g3_sim_memo.md), [power curves](figures/fig_sim_power.png) and [mathematical explanation](theory/why_thirds_matches.md). The initial [idea](research_idea.md) and [research plan](research_plan.md) remain unchanged. Their numerical claims are hypotheses for this execution.

## Results and provenance

| Question | Material |
|---|---|
| Which claims were independently checked? | [Verification record](reports/phase_checks.md), [prior art](reports/g1_recheck.md), [initial reconstruction](reports/g0_recheck.md) |
| How do we compute the test, estimator and bounds? | [Specification](docs/enabling_spec.md), [finite spectra](docs/spectral_table.csv), [G2 corrections](reports/g2_enabling_memo.md) |
| What was fixed in advance? | [Simulation settings](configs/sim_prereg.yaml), [additional challengers](configs/challenge.yaml), [file hashes](reports/prereg.sha256), [pilot](reports/phase3_smoke.md) |
| What happened with noisy responses? | [Trial report](reports/noisy.md), [1,079 cells](results/sim_summary_main.csv), [interval checks](results/noisy_bootstrap.csv), [raw partitions](results/sim_main.parquet/) |
| How much computation was needed to detect interactions? | [Full conditional grid](results/conditional_power.csv), [budget comparisons](results/budget_gate.csv), [fine costs](results/requirements_floor1.csv), [minimum 16 blocks](results/requirements_floor16.csv) |
| Where does it break? | [Rare events](reports/rare_event.log), [regression comparison](figures/fig_sim_crossover.png), [ablation](figures/fig_sim_ablations.png), [scale](results/scaling.csv) |
| What mathematical result survives? | [Common minimax distortion](theory/why_thirds_matches.md), [exact checks](reports/limit.log) |

## Reproduction

The execution used Linux, Python 3.14, g++ with C++17 and the libraries pinned in requirements.txt. Work from the project root. The following sequential commands stay within the local limits. Adjust the CPU identifiers to allowed logical CPUs if running on a different system. Use a fresh copy containing the source, tests, configs and docs to regenerate from scratch. The conditional and noisy scripts reuse completed shards. Leave the original results in place for comparison.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1
ulimit -v 3000000
taskset -pc 2,3 $$
mkdir -p results reports figures
sha256sum -c reports/prereg.sha256
.venv/bin/python -m scripts.phase0
.venv/bin/python src/spectral.py
.venv/bin/python -m pytest -q
.venv/bin/python -m scripts.check_enabling
.venv/bin/python -m scripts.check_baseline_size
.venv/bin/python -m src.runner --n-mc 20 --subset core4
.venv/bin/python -m scripts.challenge
.venv/bin/python -m scripts.fine_budget
.venv/bin/python -m scripts.grid_sensitivity
.venv/bin/python -m scripts.noisy
.venv/bin/python -m scripts.noisy_bootstrap
.venv/bin/python -m scripts.crossover
.venv/bin/python -m scripts.check_limit
.venv/bin/python -m scripts.rare_event
.venv/bin/python -m scripts.design_calibration
.venv/bin/python -m scripts.audit_results
.venv/bin/python -m scripts.make_sim_figures
```

The simulation summary reports pointwise Wilson intervals for binary outcomes, Monte Carlo standard errors for bias, and empirical coverage of the nominal 95% residual and screened ratio intervals. Read raw data a shard at a time with pandas.read_parquet to minimize memory. R = 0 in the summary denotes the adaptive rule. Rows in the raw dataset carry the realized replication count. Unavailable tests, unidentified ratios and relative errors at zero truth use missing values. Outputs from one trial share subsets across budgets. Row counts are not counts of independent data sets or real model fits.

The conditional archive contains one NumPy file per design and slice. Its axes are independent trial, block and family (diffuse quadratic, sparse quadratic, cubic, threshold). Values are squared norms after removing the block intercept and main effects, before adding noise. Summaries use double precision. Archives use single precision. Budget checks use the actual number of complete blocks. The fine sensitivity tables use the saved arrays. In the cost80 files, 385 denotes no crossing through 384. The exploratory calibration script compares scalar and order-weighted Walsh responses and is excluded from the gate evidence. No models, credentials or remote data are required.
