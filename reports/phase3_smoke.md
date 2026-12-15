# Phase 3 correctness and pilot

The 29 checks in `tests/test_dgps.py` passed. They cover complete enumeration of J(16,8), 50,000-draw linear fits for all ten scenarios, 100,000-draw variance checks for the four pilot families and a 50,000-coordinate evaluation. The small dimension keeps random in-sample linear fit below the specified threshold. The population checks use direct inner products. Products of paired differences change sign under each within-pair swap. Their squared norm equals the probability that every pair is split. Group responses use exact marginal probabilities of the 256 assignments and weighted least squares. The neural proxy uses a synthetic two-blob training set, a frozen hidden layer, a single readout update and a tanh output.

The command `python -m src.runner --n-mc 20 --subset core4` ran on one pinned logical CPU with one thread per numerical library. The 52 JSONL shards yielded 1,040 complete rows in `results/pilot_smoke.parquet`. An external counter agreed with every reported call count. The run spent 285,624 of 286,720 allowed calls in 27.09 seconds and peaked at 266.57 MiB. All methods used a cap of 256 except OLS-LOF, which requires more than 256 and used 512. Prediction risk and unreplicated controls have test_available=false and sentinel -1 in both test fields. They are excluded below.

Rejections out of 20, at d=128, k=64, variance 1, Gaussian noise variance 0.25 and nonlinear fraction 0.10.

| Method | Diffuse quadratic | Sparse quadratic | Cubic | Threshold |
|---|---:|---:|---:|---:|
| OptContrast R=2 | 14 | 13 | 13 | 18 |
| OptContrast R=4 | 14 | 15 | 18 | 19 |
| Adaptive | 9 | 15 | 12 | 14 |
| SeedContrast | 5 | 5 | 14 | 10 |
| SingleSwap | 3 | 3 | 1 | 0 |
| CompHalf | 20 | 19 | 1 | 15 |
| WalshCube | 19 | 19 | 12 | 17 |
| Saunshi23 | 2 | 2 | 1 | 0 |
| SaunshiTuned | 1 | 1 | 0 | 0 |
| OLS-LOF (double budget) | 20 | 20 | 20 | 20 |

The cubic blind spot and weak SingleSwap and Saunshi23 performance reproduce qualitatively. The strict ranking fails for R=2 on cubic by one rejection. Independent binomial draws at these two observed rates give an estimated standard error of 0.148 for the difference of -0.05. The R=4 variant beats SeedContrast in all four cells. The high quadratic rejection rates for WalshCube and CompHalf warrant direct comparison at matched budgets. This pilot checks implementation and provides limited evidence about the ordering. It cannot establish a twofold advantage.

The frozen 1,000 replications exceed both the exact worst-case binomial requirement of 625 and the largest pilot delta-method estimate of 749 for relative RMSE precision. The latter depends on a noisy fourth moment from 20 observations. Recheck achieved precision by cell and flag infinite fourth moments. See `reports/pilot_timing.json` for the loss and timing breakdown.
