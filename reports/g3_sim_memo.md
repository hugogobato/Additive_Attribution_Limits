# Decision on additive attribution limits

**Stop at G3.** The method detects nonadditivity in several realistic signal-to-noise regimes in simulation. The case for a high-impact paper rested on doing so with half the retrainings of the best dimension-independent comparator. The proposed design missed that requirement in all 72 primary comparisons. Randomizing the swap counts nearly matches its performance, and rare interactions can defeat both approaches. I recommend closing this version of the project. Preserve the finite calibrations and the mathematical result below.

## 1. Decision rule and study

The [original plan](../research_plan.md) requires 80% power at 5% significance with at most half the budget of every fair dimension-independent baseline in at least two interaction families, with 10% of systematic variance outside the additive projection. It also requires acceptable bias and false positives. The comparison concerns all such competitors, including the random cube in the [seed proposal](../research_idea.md). Identical copies of the fixed design are excluded. The [test settings](../configs/sim_prereg.yaml) and [additional challenges](../configs/challenge.yaml) were fixed before the main comparison, following exploratory pilot work. This was a local protocol freeze.

One training call here is one simulated noisy scalar response on a fixed-size subset. Systematic variance is one in the primary comparisons. The four alternatives use disjoint pair-difference products, either many quadratics, ten quadratics or many cubics, and a projected threshold on at least four of eight specified coordinates. All are normalized to residual variance 0.10. The grid crosses 64, 128 and 1,024 groups, selection fractions 1/4 and 1/2, and Gaussian noise variances 0.05, 0.25 and 0.50. Test power integrates out Gaussian errors using the conditional noncentral F distribution, averaged over 1,000 independent randomized designs per setting. An independent implementation drew the noisy responses directly for 1,079 cells, each with 1,000 trials. Several cells share masks across budgets.

## 2. Budget results

On the original doubling grid from 64 to 2,048 calls the best fixed quartet tied the best alternative in 42 of 72 settings. It needed twice as much budget in 23 and four times as much in seven. These are point-estimate crossings over R = 2, 4, 6, with at least one complete block for exact Gaussian detection. The competitors include full cubes of 8 to 64 vertices, which use all orthogonal residual contrasts. Their advantage concerns detection. They need not give a precise estimate of residual size. See the [72 comparisons](../results/budget_gate.csv) and [14,184 conditional power estimates with pointwise Monte Carlo intervals](../results/conditional_power.csv).

The conclusion survives excluding every larger cube. For a matched pair, assign either swap direction or freeze it with equal probability on a half slice. On a quarter slice assign one of the two directions with equal probability. These independent assignments produce random exchange counts. The proposed counts are deterministic. Both designs use the same number of observations per block and the same test. Coarse grid crossings against this single rival suggested seven twofold wins because one power estimate fell just below 80% and the next available budget doubled. Checking each feasible block count through the crossing removed all seven. Across the 72 settings the median ratio of random to fixed cost was 1.00, and the maximum was 624/504 = 1.238. This is at most a 19.2% reduction in calls. Requiring 16 independent quartets for both designs gave the same median and maximum. See the [refined grid](../results/grid_costs_floor1.csv) and [16-block sensitivity](../results/grid_costs_floor16.csv).

At noise variance 0.25 and selection fraction 1/2, the following are the estimated first actual call counts reaching 80% power. Each design gets its best fixed replication count from the same three options. These are discrete grid estimates without interpolation.

| Interaction | 128 fixed | 128 random | 1,024 fixed | 1,024 random |
|---|---:|---:|---:|---:|
| Diffuse quadratic | 216 | 240 | 240 | 240 |
| Sparse quadratic | 240 | 240 | 240 | 240 |
| Cubic | 240 | 264 | 240 | 240 |
| Threshold | 216 | 240 | 216 | 240 |

![Power curves for four replicates per subset](../figures/fig_sim_power.png)

To assess crossing uncertainty, each conditional power lies in [0.05,1]. Across 3,472 fixed means in the [fine comparison](../results/fine.csv), Hoeffding's inequality and a union bound give a simultaneous 95% simulation margin of 0.95√(log(2 × 3472 / 0.05) / 2000) = 0.0731. This calculation requires independent trials within each mean. It permits dependence across budgets. Comparing the earliest plausible fixed crossing to the latest plausible random crossing gives a largest ratio of 312/168 = 1.86 for the eight comparisons above. With [at least 16 quartets](../results/requirements_floor16.csv) it is 352/256 = 1.375. This sensitivity describes uncertainty on the evaluated grid, conditional on the stated models and simulation protocol. It does not establish a universal power ordering. The 72-setting refinement is a separate post hoc diagnostic.

## 3. Comparator fairness and the strongest case for continuing

[Saunshi et al., §3.2](https://arxiv.org/pdf/2210.01072) already estimate an optimal linear residual from correlations. Our slice-specific centered covariance adaptation performed poorly, with at most 8.7% rejection over the tuned grids and four main alternatives in the realized experiment. It is an adaptation of the idea. It uses a covariance interpolation and Student test, so the experiment does not measure the published implementation or establish a lower bound for all correlation methods.

The strongest objection to stopping is that random thirds borrows the scale insight. We constructed this challenger from the matching and four-query ideas in [Amireddy et al.](https://arxiv.org/pdf/2608.21730) and [Bogdanov and Prakriya](https://doi.org/10.4230/LIPIcs.ICALP.2021.33). The published product resampling law would use probabilities 1/4, 1/4, 1/2. That weaker control is shown separately in the power plot. Random thirds is a study-designed, untuned variant. Its detection test needs no spectral constants. Conditioning the counts to equal the proposed size would make the two experiments identical, which is why the comparison uses unconditioned assignments. As an additional check, a balanced split of 22,21,21 pairs at d=128 has 4.74% worst population bias, below the best equal-swap design's 5.01%.

The [mathematical check](../theory/why_thirds_matches.md) proves an asymptotic minimax relative distortion of 1/17 for positive mixtures of uniformly relabeled, disjoint two-direction exchange energies with a single scalar calibration, at limiting fractions from 1/4 to 1/2. Fixed and randomized sizes both attain it. The proof uses a cubic upper bound and a uniform high-degree tail argument. The [integer checks](limit.log) cover 87,235 feasible ordered size pairs. This is a useful result for a possible technical note. It limits the distinctive contribution of tuning one exchange size. It does not exclude more general experimental designs. A persistent spectral error also prevents converting Monte Carlo accuracy for the contrast into arbitrary-precision accuracy for the target.

## 4. Estimation and uncertainty

At d=128, k=64, noise variance 0.25 and a cap of 256 calls, six replicates allow ten full quartets, or 240 calls. Direct noisy trials gave the following results. Power intervals are pointwise 95% Wilson intervals. Coverage refers to the nominal 95% Student interval for the residual with spectral uncertainty included.

| Family | Fixed power (interval) | Random power (interval) | RMSE fixed / random | Fixed coverage |
|---|---:|---:|---:|---:|
| Diffuse quadratic | .819 (.794, .842) | .829 (.804, .851) | .0657 / .0615 | .874 |
| Sparse quadratic | .824 (.799, .846) | .794 (.768, .818) | .0652 / .0649 | .871 |
| Cubic | .828 (.803, .850) | .803 (.777, .826) | .0650 / .0654 | .867 |
| Threshold | .825 (.800, .847) | .821 (.796, .844) | .0656 / .0667 | .891 |

All four fixed relative biases were within 4.1%. Coverage missed the planned 92% to 97% band. In a separate check the studentized bootstrap attained .923 for diffuse quadratics at the cost of widening the median interval from .244 to .341. In the nearly constant setting 225 of 1,000 ceiling ratios passed screening and 64 of the retained Fieller intervals were unbounded. See the [noisy trial analysis](noisy.md), [summary](../results/sim_summary_main.csv) and [interval sensitivity](../results/noisy_bootstrap.csv). Sixty cells are flagged for precision, including all 48 heavy-tail cells. The Gaussian null ranged from 3.3% to 6.7% for the fixed design. Symmetric sign tests became conservative with only five blocks.

## 5. Rare interactions explain a sharper failure

For AND on eight specified groups, remove its intercept and linear projection, normalize it to variance .10 and add a linear signal of variance .90. The removed and added affine parts vanish in every contrast. The raw AND can change the contrast only if all eight groups occur together in one corner and touch both moving blocks. Otherwise, any nonzero values occur in canceling pairs or in all four corners. With k=64, d=128 and s=22, inclusion-exclusion gives the probability of an active block as

    π = 4 [C(64,8) − 2 C(42,8) + C(20,8)] / C(128,8) = 0.01172336.

The four counted events are disjoint. With ten blocks the probability of no active block is 88.88%. Conditional on that event the Gaussian contrast F test has its null law. Even perfect detection on every remaining design would give power at most 1 − .95(1−π)¹⁰ = 15.57%. Averaging noncentral F probabilities over the binomial number of active blocks gives 15.57% to the same precision. Complementation gives the corresponding OR result. Repeating the same masks cannot fix a missed interaction. At least 133 independent blocks are necessary to reach 80% power with this test and design.

The observed powers were 14.4% and 14.7%, and residual interval coverage was just 18.5% and 19.9%. The expected point estimate is nevertheless .1021 for a target of .10. Average bias is a poor measure of practical reliability in this example. See the [exact calculation](rare_event.log) and [code](../scripts/rare_event.py). This failure concerns the specified rare alternatives. It does not estimate their prevalence in neural networks.

## 6. Ablations and crossover

The single exchange was weak. Complementary halves missed cubic interactions. The eight-vertex Walsh test at four replicates reached .990 power on diffuse quadratics and .691 on cubics, with residual biases +.0357 and −.0467. Independent pilot allocation cost power at the main 256-call cap. At high noise, adaptive power at 512 calls was .667 versus .798 for six fixed replicates. Allowing a hypothetical pilot to choose any integer replication count with at least 16 main quartets and charging it nothing still gave at most .560 estimated power at half the random comparator cost across the [refined settings](../results/pilot_bound_floor1.csv). Infeasible budgets are coded zero. This envelope applies to an independent discarded pilot and the specified main test.

![Ablation results](../figures/fig_sim_ablations.png)

At 32 groups and 256 calls, Gaussian regression lack of fit attained .921 versus .877 for fixed quartets with four replicates. The regression test loses residual degrees of freedom when the number of masks does not exceed the number of groups. The quartet remained effective at 50,000 groups, with diffuse quadratic power .956 versus .968 at 128 groups at 512 calls, noise variance .25. Both random and fixed quartets cancel arbitrary additive effects, leaving no mechanism for a large-coefficient rescue of the budget claim.

![Regression crossover](../figures/fig_sim_crossover.png)

## 7. Deviations, checks and evidence boundary

The [initial audit](g2_enabling_memo.md) found counterexamples to the universal finite bias and rounding claims. I used finite grid optima, zero rejection on the deterministic additive null, a pooled Gaussian F test for homoscedastic Gaussian errors and split-sign tests for symmetric stress cases. No distribution-free coverage is claimed. The full grid at residual .10 covers the primary Gaussian detection question. The remaining noise, effect-size and coverage checks used the 128-group half slice. OLS and quartet power are invariant to additive sparsity under this model, so the [crossover](../results/sim_crossover.parquet) computes one common value for those sparsities. [Ridge and Lasso](../results/cv_risk.csv) received 100 prediction-risk trials per cell at 32 and 256 groups. Their full secondary grid was omitted because prediction risk includes coefficient error and cannot establish the additive null. A full Cartesian sweep of every method and secondary setting was not run. No CIFAR-10 outcomes were collected.

One GPT-6.3 Astra subagent handled each of phases 0 through 4, with separate checks by the coordinator. All 63 tests passed. The [audit](audit.log) checked trial completeness, call counts and aggregate results, and independently verified the noncentral F calculation. Read the [verification record](phase_checks.md) and [reproduction instructions](../README.md). All simulations ran locally with affinity restricted to two logical CPUs and memory below the authorized 4 GiB.

## 8. Final disposition

**KILL under the original impact criterion.** The method has value as a diagnostic for diffuse signals. The speed claim fails against a genuinely different, low-cost comparator, even after excluding the larger cubes. Neither high dimension nor large linear effects rescue it. The same limits affect a proposed quantitative interpretation, and reliability on rare interactions is poor. The surviving theorem is too narrow on its own to justify the planned high-impact empirical paper. This ends the planned sequence before CIFAR-10, further theory investment and manuscript drafting. There was no Colab or GitHub activity.
