# Gate G2 decision

**PIVOT under the original criteria. Scoped GO for falsification using finite per-design constants and explicit noise models.** The rounded exchange rule fails on finite slices. A noiseless exact additive null must also have zero rejection probability. The requested positive lower bound for that case is incompatible with the deterministic test. These two corrections are visible changes to the plan. No universal bias, power, or confidence coverage guarantee follows.

## WP 2.1

The full transition calculation on all 924 subsets at (12,6), every distance and one harmonic representative per degree 0 through 6, had maximum absolute discrepancy zero. Permutation symmetry makes the eigenvalue common within each degree. Exhaustive comparison with the unpruned grid passed through d=64. Degree-two seed values and the complementary-half odd-degree zeros reproduce. The 50,000-dimensional search and full selected spectrum took 0.0091 s in reports/enabling_independent.log. The million-dimensional half-slice check also passed. See docs/spectral_table.csv and the recurrence, trace pruning proof and limiting-sequence optimization in docs/enabling_spec.md.

| d | k | rounded s | optimal equal s | min | max | worst relative bias |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 16 | 5 | 6 | 3.72857 | 4.65000 | 11.00% |
| 64 | 17 | 8 | 8 | 3.40077 | 4.00731 | 8.19% |
| 70 | 7 | 3 | 3 | 2.05925 | 4.04102 | 32.49% |
| 128 | 32 | 16 | 16 | 3.62241 | 4.00346 | 5.00% |
| 128 | 64 | 21 | 22 | 3.63023 | 4.01290 | 5.01% |
| 512 | 256 | 85 | 86 | 3.57587 | 4.00000 | 5.60% |

At (64,17) even the best equal design violates both the 3.50 floor and 1.15 ratio. At (70,7) the exact 10% slice misses the 2.30 floor. These are mathematical counterexamples to the acceptance criteria. Neither exhibits a blind degree. Do not infer a uniform bound from the 24 tabulated rows. Relative bias certificates refer to population rescaling, with sampling error on top.

## WP 2.2

All 12 methods obeyed their call caps. The deterministic additive quartet, cube and swap scores were zero within tolerance. The adaptive estimator counts the pilot, excludes it from inference and enforces the main block floor. Joint estimation screens near-constant ratios and blind spectra. The suite exercises Student, BCa, percentile-t, delta and Fieller paths. It does not establish coverage.

At d=64, k=32, B=256, the 500 independent runs used a pure quadratic signal on four indices with sigma squared 0.25. The results below use exact split-pair probabilities and the computed degree-two weight.

| Target | Truth | Mean | Error in MC SE |
| --- | ---: | ---: | ---: |
| Noise variance | 0.250000 | 0.248734 | -0.95 |
| Systematic variance | 0.258132 | 0.253977 | -1.62 |
| Q | 0.991803 | 0.963706 | -1.46 |

At 32 quartets and two runs, additive block means were constructed directly to condition out irrelevant linear coefficients. Independent trial frequencies at nominal 5% were 101/2000 (5.05%) for the pooled Gaussian F test, 104/2000 (5.20%) for the split-sign test on Student t with five degrees of freedom, and 85/2000 (4.25%) for the split-sign test on symmetric heteroscedastic noise. Each meets the stochastic 3.5% to 6.5% target. These checks have roughly 0.5 percentage point Monte Carlo SE. The tests require the assumptions in the specification.

An auxiliary 500-run diagnostic at (64,32), B=256 gave Gaussian and t5 rejection counts of 27 and 30 for the small correlation grid, 22 and 33 for the wider grid, and 31 and 19 for OLS. The wider grid t5 rate of 6.6% narrowly misses the 6.5% point criterion. A single 500-run proportion has roughly one percentage point SE at 5%. Treat the covariance Student approximation and non-Gaussian OLS F calibration as unverified. Ridge and Lasso test prediction risk only. The unreplicated positive control deliberately retains noise bias.

## WP 2.3

The suite snapshot in reports/g2_tests.log passed 59 tests in 16.38 s including concurrently available DGP and integration checks. The first 28 estimator and spectral checks also have separate output in reports/enabling_independent.log. PyYAML parsed configs/sim_prereg.yaml. The separate conditional Gaussian experiment is frozen in configs/challenge.yaml. Both hashes are recorded in reports/prereg.sha256. These are prospective comparisons after earlier pilot evidence, without a claim of independent external registration. A thousand independent trials give worst-case binomial SE 0.01582. A 5% relative RMSE precision target depends on squared-loss dispersion and requires verification by cell.

Reproduce from the project directory with the installed environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 1600000
taskset -c 2 .venv/bin/python src/spectral.py
taskset -c 2 .venv/bin/pytest -v tests/
taskset -c 2 .venv/bin/python -m scripts.check_baseline_size
sha256sum -c reports/prereg.sha256
```

The scoped decision allows direct attempts to falsify the twofold detection claim using an exactly calibrated Gaussian comparator and symmetric-noise sensitivity. Report each design's spectral distortion separately. Preserve the original gate failure in any subsequent decision.
