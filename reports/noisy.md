# G3 realized-noise check on J(128,64)

At a budget of 256 and six replicates per vertex, OptContrast and Thirds both use ten quartets (240 calls). Across four families the observed power differences range from −1.0 to +3.0 percentage points. The observed 80% crossing on a coarse budget grid can change with a few rejections. The twofold claim should therefore also be checked against conditional Gaussian power and a finer budget grid.

| Family | Opt power | Thirds power | Opt RMSE | Thirds RMSE | Opt relative bias | Thirds relative bias | Opt 95% coverage | Thirds 95% coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Diffuse degree 2 | .819 | .829 | .0657 | .0615 | −3.9% | −4.6% | .874 | .878 |
| Sparse degree 2 | .824 | .794 | .0652 | .0649 | −2.1% | −6.7% | .871 | .853 |
| Cubic | .828 | .803 | .0650 | .0654 | −4.0% | −4.1% | .867 | .860 |
| Threshold | .825 | .821 | .0656 | .0667 | +0.1% | −0.7% | .891 | .877 |

The signal variance was 1, residual variance .10 and Gaussian noise variance .25. For the dense additive null with mean 2 and variance 1, rejection rates across all budgets and fixed replication counts were .033–.059 for Opt and .042–.065 for Thirds. Adaptive power at 256 calls ranged from .679 to .696 across the four alternatives. Its 95% coverage was .922–.936. In contrast, the fixed six-replicate Opt intervals fell below the .88 severe failure threshold in three families. Detection calibration and interval calibration diverge at small block counts.

## Interval sensitivity

In an independent 1,000-trial check at the same budget and replication count, the Student, BCa and percentile-t residual intervals covered at rates .889, .871 and .923 for diffuse interactions and .860, .857 and .921 for one interaction. The median percentile-t widths increased to .341 and .397 from Student widths of .244 and .261. For one interaction and signal variance .02, the three rates were .917, .852 and .904. The ratio screen retained only 225 of 1,000 trials in this last case. Of these, 64 Fieller intervals were unbounded and the median width was 9.37. Conditional coverage of .973 gives little assurance of precision there. See `results/noisy_bootstrap.csv` for the delta comparison and counts. These checks use 1,999 bootstrap draws per trial.

## Design and reproducibility

Use `python -m scripts.noisy` for the partitioned dataset `results/sim_main.parquet` and `results/sim_summary_main.csv`. Use `python -m scripts.noisy_bootstrap` for the independent sensitivity run. Cap BLAS and OpenMP threads at one. The full dataset can be read with pandas or queried shard by shard to conserve memory. Completed shards are reused. Regenerate in a fresh results directory after changing the design. Runtime per row is the shard's amortized wall time, peak memory is cumulative process RSS in MiB. The initial run staged shards under `results/shards/noisy` before moving them to their final directory.

The simulation uses `src.dgps.make_dgp` with a fixed surface (coefficient seed 0). Independent trial streams use the preregistered master seed, hash of the scenario arguments, method, rho and stage, and the replicate index. Fixed designs share block prefixes across budgets within each R. Different R values use successive draws. The adaptive pilot is charged, discarded and followed by an independent sample for inference. Summaries label adaptive by R=0, and raw rows retain actual R. WalshCube at 128 calls and R=6 has just two blocks, so it is excluded from joint estimation. The separate conditional detection calculation can use fewer than three blocks.

Thirds assigns each matched pair independently to the first flip, second flip or frozen group with equal probability. Repeated vertices still cost calls. For degree j, the expected weight is 4 − 8 E[μ_j(X)] + 4 E[μ_j(Y)], with X binomial(64,1/3) and Y binomial(64,2/3), from the two adjacent and one opposite distance laws. This allows the same midpoint calibration and spectral interval mapping as for fixed quartets. The adaptive and fixed algorithms follow `docs/enabling_spec.md`. Tests in `tests/test_noisy.py` compare the vectorized estimators to the reference implementation on identical observations.

Power is the rejection fraction, hence size under the null. The CSV includes pointwise Wilson limits and bias standard errors. Every cell has 1,000 trials, so the maximum binomial standard error is .01582. Ratio metrics condition on retaining a result. Blind designs and methods without a ratio have zero retained results. Unreplicated has no valid test. Blank fields indicate quantities unavailable or undefined. No post-hoc clipping is applied to point estimates. RMSE relative SE uses the sample standard deviation of squared loss divided by twice the sample mean squared loss and the square root of trial count. All Student-t₄ cells are flagged regardless of this plug-in value because fourth moments need not exist.

## Other controls and stress tests

The centered, replicate-debiased Saunshi23 slice adaptation rejected .038–.067 of the four core alternatives across budgets, compared with .033–.057 under the null. The best observed rejection rate among all alternative cells and tuned grids was .087, with null rates .038–.070. SingleSwap never exceeded .103. CompHalf rejected only .037–.057 on the pure cubic alternative, consistent with its blind degree. The original Gaussian advantage over those methods does not establish separation from Thirds.

With 999 random sign draws at budget 256 and six replicates, Opt rejected .455 under each of heteroscedastic and Student-t₄ noise, while Thirds rejected .441 and .449, respectively. At budget 128 with six replicates and just five blocks, Opt null rejection was .020 and .015, below the two-sided calibration target. With continuous symmetric scores the most extreme ordering has probability 1/32 at this block count. Monte Carlo sign sampling adds further variability. Other null cells for this stress test ranged from .037 to .062. These diagnostics do not establish validity under asymmetric noise.

For diffuse degree two with fraction .10 and noise variance .50, adaptive power was .224, .374, .667 and .899 with increasing budget. Fixed R=6 achieved .374, .549, .798 and .960. Both crossed .80 at 1,024 in this realized sample. The fixed rate at 512 is just .002 below the target. There is no evidence here of the preregistered 25% adaptive budget reduction.

## Range and omissions

The complete realized run contains 1,079,000 observations in 1,079 cells and 119 shards. The checks found no missing trial IDs, duplicate run IDs or budget violations. Sixty cells carry a precision flag, including 48 Student-t₄ cells. Across all 48 additive settings per method with dense or five-sparse coefficients and variance one or five, Gaussian null rejection ranged from .033 to .067 for Opt and .042 to .065 for Thirds. In the noiseless degree-two, cubic and mixed settings, the maximum observed absolute relative biases over budgets and R were 6.66% and 7.63% respectively.

The four main families do not capture the worst failure. At 256 calls and six replicates, Opt power was .144 for AND, .147 for OR and .674 for the neural proxy. Its nominal 95% residual interval covered at rates .185, .199 and .747 respectively. Thirds returned powers .153, .144 and .677, with coverage .205, .191 and .758. Rare events can dominate the expected signal while going unobserved in ten quartets. Reporting only the small average bias on those groups would obscure this failure.

This realized-noise run isolates the half slice at d=128. All methods in this report share the main four alternatives and dense null. Opt and Thirds also cover sparse and large additive nulls, non-Gaussian or heteroscedastic noise, single interactions, near-constant signals, noiseless alternatives and additional grouped signals. Opt, Adaptive and Thirds cover the diffuse Gaussian strength grid. Regression, other dimensions and larger random cubes are outside this dataset. Bootstrap sensitivity was limited to three Opt settings.
