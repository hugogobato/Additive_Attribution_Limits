# Research Plan: How Much Can Additive Data Attribution Ever Explain? A Noisy Retraining Experiment

> **Portability & Scope Notice:** This plan is fully self-contained and VM-ready. All file paths are relative to the project root `./` (intended as the repository directory containing `research_idea.md` and `research_plan.md`). Every phase downstream of an uncleared gate is marked `DORMANT UNTIL GATE n`. Immediate actions stop at the next unresolved gate (**G2**).

---

## 1. Executive Verdict

1. **Current classification:** `promising but unproven`.
2. **Confidence and evidence level:** Medium-high on validity and prior-art positioning (G0 backed by E4 exact symbolic/numerical verification; G1 backed by E3 primary-source inspection of `arXiv:2210.01072`, `arXiv:2608.21730`, `arXiv:2610.24721`, and `arXiv:1406.0142`), `UNTESTED` on full multi-regime simulation (G3) and real-model CIFAR-10 empirical value (G4).
3. **One-sentence proposed contribution:** A dimension-free, replicate-debiased second-order exchange-contrast experiment on the fixed-size Boolean slice $J(d, k)$ that annihilates additive signal identically to test and quantitatively bound the irreducible non-additive variance $R_*$ (and additive attribution ceiling $R_{\mathrm{add}}^2$) within $\pm 5.9\%$ worst-case spectral bias using hundreds rather than tens of thousands of noisy model retrainings.
4. **Role separation:**
   - **Real contribution:** Exact degree-0/degree-1 annihilation on the fixed-size Boolean slice combined with minimax-optimal exchange scale $s^* = \min(\lfloor k/2 \rfloor, \operatorname{round}(\frac{2}{3}k(1-p)))$ and replicate-U-statistic noise debiasing, turning a qualitative property test into a tight quantitative three-way variance decomposition ($\operatorname{Var}(Y) = W_1 + R_* + \sigma^2$) with $O(1/\varepsilon^2)$ sample complexity independent of $d, a, \|b\|$.
   - **Computational engine:** Exact Eberlein-polynomial spectral calibration on $J(d, k)$ plus optimal within-quartet replicate allocation $R^*$ (and optional $2^3$ Walsh-Hadamard block reuse as an ablation).
   - **Application:** Pre-attribution diagnostic auditing on CIFAR-10 (progressing from frozen-feature linear/MLP probes to small CNN / ResNet-9 FFCV models), mapping which test examples and training-data granularities can versus cannot be explained by additive TDA (datamodels, TRAK, influence functions) before committing to nonlinear TDA (such as Tensor Network Datamodels).
   - **Decoration (to cut or keep strictly secondary):** Heavy algebraic combinatorics beyond Eberlein eigenvalues (such as full Young-tableaux basis constructions), high-order ($q \ge 4$) hypercube block designs, or bespoke deep-learning TDA architectures.
5. **Strongest reason the idea could become a strong field paper:** Live E3 prior-art auditing uncovered Saunshi et al. (ICLR 2023, `arXiv:2210.01072`), which asks the exact same diagnostic question via 2-point noise stability + Vandermonde inversion. Because 2-point noise stability fails to cancel degree-0/degree-1 main effects, it suffers $O(1/\varepsilon^3)$ scaling and catastrophic variance leakage (only 6–8% power at $B=256$ in our Phase-0 check, and 36,000 models in their CIFAR-10 experiment). Exact second-order slice contrasts with minimax scale $s^*$ and replicate U-statistics directly solve that core bottleneck (54–58% power at $B=256$, 88% at $B=512$, and $\pm 5.9\%$ worst-case spectral distortion across all nonlinear degrees simultaneously), directly serving the rapidly growing non-additive TDA community (Heidari et al., 2026; Heo et al., 2026).
6. **Strongest reason it could fail or become incremental:** On realistic neural networks (CIFAR-10 ResNet-9), either (a) retraining noise $\sigma^2$ could swamp $R_*$ on individual test points so severely that practical budgets ($B \le 2{,}000$) lack power except on extreme outliers, or (b) a carefully tuned, centered/debiased version of Saunshi et al. (2023) or a sparse-Lasso / OLS-lack-of-fit estimator (when $d$ is small or $b$ is very sparse) could match our estimator in the realistic operating region.
7. **Next unresolved gate:** **G2 (Enabling formalization)**.
8. **Single cheapest decisive next action:** Execute Work Packages **WP-2.1**, **WP-2.2**, and **WP-2.3** to finalize the exact finite-sample specification (estimator, minimax multiplier, variance/CI formulas, replicate allocation rule $R^*$, and edge-case screening rules) and pass deterministic unit-test verification before launching the Phase-3/4 simulation suite.

---

## 2. Idea Reconstruction and Claim Decomposition

### 2.1 Faithful Reconstruction of the Seed Proposal
1. **Scientific problem and why it matters:** Training-data attribution (TDA) methods (linear datamodels, TRAK, influence functions, Data Shapley/Banzhaf) assume or approximate model behavior as additive across training units. When strong synergies, redundancies, or threshold interactions exist, additive attribution is fundamentally misspecified, yet fitting full datamodels (hundreds of thousands of retrainings) or nonlinear surrogates (tensor networks) just to discover non-additivity wastes massive compute.
2. **Unit of analysis and observable data:** A training dataset partitioned into $d$ disjoint training groups $[d] = \{1, \dots, d\}$ (including individual examples when $d = N$). Each observation is a noisy scalar model evaluation $Y^{(r)}(S) = f(S) + \varepsilon^{(r)}(S)$ on a fixed-size subset $S \in \binom{[d]}{k}$ for independent training replicate $r$, where $f(S) = \mathbb{E}[Y(S) \mid S]$ and $\mathbb{E}[\varepsilon^{(r)}(S) \mid S] = 0$.
3. **Intervention / decision problem:** Experimental design over training subsets $S \in \binom{[d]}{k}$ to decide whether additive TDA is adequate ($R_*$ small) or fundamentally insufficient ($R_*$ large) before paying for full attribution.
4. **Target estimand:** Irreducible non-additive variance
   $$
   R_* = \inf_{a \in \mathbb{R},\; b \in \mathbb{R}^d} \mathbb{E}_{S \sim \mathrm{Unif}(\binom{[d]}{k})}\!\left[\left(f(S) - a - \sum_{j \in S} b_j\right)^2\right],
   $$
   and, when $\operatorname{Var}(f(S)) > 0$, the additive explanation ceiling $R_{\mathrm{add}}^2 = 1 - R_* / \operatorname{Var}(f(S))$.
5. **Proposed mechanism:** Sample $S \in \binom{[d]}{k}$, exchange two disjoint $s$-subsets $A_1, A_2 \subset S$ with disjoint $B_1, B_2 \subset S^c$ to form $(S, S_1, S_2, S_{12})$, compute $D^{(r)} = Y^{(r)}(S) - Y^{(r)}(S_1) - Y^{(r)}(S_2) + Y^{(r)}(S_{12})$ on $R=2$ independent replicates, and average $D^{(1)} D^{(2)}$ across $M$ quartets. Additive terms cancel identically; cross-replicate multiplication removes retraining noise bias.
6. **Assumptions:** Fixed subset size $k$; uniform slice sampling; conditional independence of retraining noise across replicates given $S$; finite fourth moments of $Y(S)$ for CLT/CI validity; identical training distribution and hyperparameter protocol across the four subsets in a quartet.
7. **Claimed contributions:** (i) Exact spectral link between contrast energy $\mathbb{E}[D^2]$ and $R_*$ on the Boolean slice, (ii) dramatic power gain of large exchanges over single-element exchanges ($s=1$) while avoiding the odd-degree blind spot of complementary halves ($s=k/2$), (iii) exact noise debiasing under stochastic retraining, and (iv) an upfront diagnostic separating additive-friendly from interaction-dominated test points on CIFAR-10.
8. **Intended evidence:** Spectral eigenvalue analysis, synthetic simulations testing 80% power at half the budget of baselines at 10% non-additive variance across $\ge 2$ interaction families, and CIFAR-10 empirical studies benchmarked against MadryLab Datamodels.
9. **Intended audience and venue tier:** Machine learning methodology and theory/interpretability community; target venues NeurIPS, ICML, JMLR.

### 2.2 Claim Decomposition Table

| Claim | Type | Feasibility | Novelty | Importance | Evidence status | Keep, cut, or pivot |
|---|---|---|---|---|---|---|
| Second-order slice exchange contrast cancels all degree-0/1 terms identically and removes retraining noise via replicate products | `enabling` | High | Medium (ANOVA contrasts + replicates known; slice TDA synthesis new) | High | E4 (verified analytically & numerically) | **Keep** |
| Minimax-optimal exchange scale $s^* = \min(\lfloor k/2\rfloor, \operatorname{round}(\frac{2}{3}k(1-p)))$ yields $\le \pm 5.9\%$ worst-case spectral distortion across all $\ell \ge 2$ and $\approx 3\times$ lower budget than seed $s=k/4$ | `contribution` | High | High (new sharp quantitative sandwich on $J(d,k)$) | High | E4 (Phase-0 verified) | **Pivot/Refinement** (promote over seed $s=k/4$; keep $s=k/4$ as ablation) |
| Optimal multi-replicate U-statistic allocation $R^* \approx 1 + \sqrt{32\sigma^4/\operatorname{Var}(D_0^2)}$ + simultaneous three-way variance decomposition $\operatorname{Var}(Y) = W_1 + R_* + \sigma^2$ | `contribution` | High | Medium-High | High | E4 (Phase-0 verified) | **Pivot/Refinement** (keep $R=2$ as ablation) |
| Dimension-free $O(1/\varepsilon^2)$ testing/estimation beating Saunshi et al. (2023) ($O(1/\varepsilon^3)$) and regression datamodels by $\ge 2\times$ budget at 80% power | `contribution` | Medium-High | High | High | E4 (toy check); `UNTESTED` (full ladder) | **Keep** (primary Gate G3 test) |
| Exact Eberlein-polynomial spectral bounds on $J(d,k)$ | `engine` | High | Medium (uses Filmus 2016 / Johnson scheme) | High | E4 (verified) | **Keep** (minimum enabling math) |
| $2^3$ Walsh-Hadamard block reuse separating degree-2 vs. degree-$\ge 3$ interactions | `engine` | High | Medium | Medium | E4 (Phase-0 verified: $1.39\times$ testing speedup, wider ratio 1.32) | **Keep as ablation/secondary** (do not clutter core estimator) |
| CIFAR-10 diagnostic audit mapping additive ceilings across probes, CNNs, and test-example difficulty | `application` | Medium-High | Medium-High | High | `UNTESTED` (data feasibility checked) | **Keep** (Gate G4) |
| Multi-scale signed polynomial inversion to make $\lambda_\ell$ exact for $\ell = 2, 3, 4$ | `decoration` | Medium | Low (reintroduces Vandermonde variance amplification) | Low | E4 (positive 2-scale mix only improves ratio 1.105 to 1.101) | **Cut** (single scale $s^*$ already achieves ratio $1.105$) |

### 2.3 Structural Diagnosis (Seven Load-Bearing Answers)
- **Load-bearing contribution:** Exact annihilation of degree-0/degree-1 additive variance on the fixed-size Boolean slice combined with the minimax-optimal exchange scale $s^*$ and replicate-debiased U-statistic $R^*$, delivering a dimension-free, $\pm 5.9\%$-accurate quantitative estimator and calibrated hypothesis test for $R_*$ and $R_{\mathrm{add}}^2$ without fitting $d$ parameters or suffering Vandermonde amplification.
- **Load-bearing assumption:** Independent stochastic retraining replicates given $S$ (no shared noise across replicates $a \neq b$ on the same quartet) and non-negligible interaction signal relative to $\sigma^2/\sqrt{M}$.
- **Most dangerous prior-art collision:** **Saunshi, Gupta, Braverman, & Arora (ICLR 2023, `arXiv:2210.01072`)**, which directly estimates linear datamodel residual error $B_{\ge 2}$ without fitting a datamodel using 2-point noise stability + Vandermonde regression.
- **Strongest simple baselines:** (1) **Replicate-debiased, mean-centered slice adaptation of Saunshi et al. (2023)** (strongest published dimension-free incumbent), (2) **Replicate-debiased OLS lack-of-fit ANOVA estimator** when $B > 2d$ (exact unbiased regression incumbent in small-$d$ regimes), and (3) **Cross-validated Ridge / Sparse-Lasso linear datamodel with replicated held-out residual** (strongest practical regression incumbent when $b$ is sparse).
- **Cheapest decisive experiment:** Head-to-head equal-budget power and RMSE comparison at $d \in \{64, 128, 1024\}$, $R_*/\operatorname{Var}(f) \in \{0, 0.05, 0.10, 0.25\}$, $\sigma^2/\operatorname{Var}(f) \in \{0.05, 0.25, 0.50\}$ across diffuse degree-2, sparse degree-2, pure degree-3, and neural-threshold interactions against all three strongest baselines (Gate G3).
- **Hardest credible referee objection:** *"Saunshi et al. (ICLR 2023) already showed how to estimate the linear datamodel residual without fitting a datamodel, and in small-$d$ group attribution OLS lack-of-fit is exact; why does a 4-point slice contrast justify a full NeurIPS/ICML paper rather than a minor variance-reduction note, and does it actually reveal something actionable on real neural networks where SGD noise is large?"*
- **Attractive component to cut:** Multi-scale Vandermonde deconvolution over several $s$ values and deep algebraic-combinatorics generalizations beyond $J(d, k)$. Phase-0 math proved a single scale $s^*$ already achieves spectral ratio $1.105$ (vs. $1.101$ for the best 2-scale positive mix), so multi-scale deconvolution adds complexity and variance for negligible ($0.4\%$) spectral gain.

---

## 3. Fatal-Flaw Certificate (Phase 0 & Gate G0)

### 3.1 Phase-0 Validity Checks (All 8 Mandatory Checks)

| # | Check | Finding & Exact Witness | Classification |
|---|---|---|---|
| 1 | Definitions & mathematical typing | $f: \binom{[d]}{k} \to \mathbb{R}$ is square-integrable on finite slice $\binom{[d]}{k}$; $V_0 \oplus V_1$ spans $\{a + \sum_{j\in S} b_j\}$ (unique up to shift $a \mapsto a - kc, b_j \mapsto b_j + c$); $R_* = \sum_{\ell=2}^{\min(k, d-k)} W_\ell$ is uniquely defined. Feasibility of disjoint exchange requires $2s \le \min(k, d-k)$. | Passed (no defect) |
| 2 | Consistency & non-vacuity of assumptions | Conditional noise independence across replicates $\varepsilon^{(a)}(S) \perp \varepsilon^{(b)}(S') \mid \text{quartet}$ for $a \neq b$ is achievable by design via independent random seeds/data shuffles/initializations. **Caveat:** If a practitioner fixes weight initialization $\theta_0$ across replicates, $f(S)$ becomes $f(S; \theta_0)$ (conditional estimand); documentation must distinguish unconditional vs. fixed-init targets. | Nonblocking caveat (explicit protocol rule) |
| 3 | Identification under observation scheme | $\mathbb{E}[\hat{Q}_{R,m}] = \sum_{\ell \ge 2} \lambda_\ell(d, k, s) W_\ell$ is exact for any heteroscedastic zero-mean noise $\sigma^2(S)$. Thus $R_*$ is **partially identified within the exact sharp spectral interval** $[\mathbb{E}[D^2]/\lambda_{\max}, \mathbb{E}[D^2]/\lambda_{\min}]$, which narrows to $\pm 5.9\%$ relative width at $s^* = \min(\lfloor k/2\rfloor, \operatorname{round}(\frac{2}{3}k(1-p)))$ for $p \in [1/4, 1/2]$. **Exact non-identification witness for $s = k/2, p = 1/2$:** Any odd-degree function $f \in V_3$ satisfies $D \equiv 0$ identically ($\lambda_{2m+1} = 0$). **Ratio caveat:** $R_{\mathrm{add}}^2 = 1 - R_*/\operatorname{Var}(f(S))$ is unidentified when $\operatorname{Var}(f(S)) = 0$ (constant test point). | Demonstrated defect in $s=k/2$ (avoided by $s^*$); nonblocking caveat on ratio $R_{\mathrm{add}}^2$ (screen $\operatorname{Var}(f) > 0$) |
| 4 | Existence & well-definedness of target and method | Exact Eberlein polynomial eigenvalues verified symbolically and numerically for $d \in \{32, 128, 512\}$ and $p \in \{0.125, 0.25, 0.5\}$. Seed table verified to 5 decimal places: $s=1 \implies 0.12917, 0.00787, 0.00049$; $s=k/4 \implies 2.06667, 2.01587, 2.00392$. | Passed (E4 verified) |
| 5 | Information leakage / unavailable variables | Estimator uses only subset indicator design $(S, S_1, S_2, S_{12})$ and noisy scalar outputs $Y^{(r)}$. No oracle knowledge of $a, b, \sigma^2$, or interaction degree is required. | Passed (no defect) |
| 6 | Mismatch between method and target | **Granularity mismatch risk:** Grouping $N$ examples into $d$ blocks targets $R_*^{\text{group}}$, not $R_*^{\text{example}}$. Because our estimator is dimension-free in $d$, it applies directly at $d = N$ (individual examples) or at explicit scientific group granularity without conflating the two. **Seed suboptimal scale:** Seed $s = k/4$ has $\lambda_{\max}/\lambda_{\min} \approx 2.00$ (up to $\pm 33\%$ point-estimate bias between deg-2 and deg-4+); Phase-0 refinement $s^* \approx k/3$ cuts distortion to $\pm 5.9\%$. | Minor mismatch in seed $s=k/4$ (repaired by explicit refinement $s^*$) |
| 7 | Smallest counterexamples & degenerate cases | (a) Complementary halves ($s=k/2, p=1/2$) gives 0% signal on all odd degrees $\ell=3,5,\dots$ (verified: 6% rejection = Type-I error on pure deg-3). (b) Single swap ($s=1$) collapses as $O(1/d^2)$ (verified: 6–8% rejection at $d=128, B=256$; needs $8 \times 10^7$ models for 80% power at $\sigma^2=0.25$). (c) Extreme $R$ with tiny $M < 10$ breaks CLT inference and hurts heavy-tailed sparse interactions (enforce $M \ge 16$). (d) Under $H_0$, unbiased $\hat{R}_*$ takes negative values ~50% of the time (must not clip before testing/averaging). | Counterexample-verified; guardrails encoded in G2 |
| 8 | Known equivalence making machinery vacuous | Does our contrast reduce to Saunshi et al. (2023) or classical Sobol indices? **No.** Saunshi et al. use 2-point correlations $f(x)f(x')$ on the hypercube without cancelling $B_0, B_1$; classical Saltelli/Owen Sobol contrasts require independent product coordinates (not fixed-size slices) and estimate per-coordinate indices in $O(d)$ evaluations. | Passed (non-vacuous) |

### 3.2 Phase-0 Toy Verification Table (E4 Numerical Witness)
Setup: $d = 128, k = 64$, systematic variance $\operatorname{Var}(f(S)) = 1.0$, retraining noise $\sigma^2 = 0.25$, equal budget $B = 256$ model trainings, $N_{\text{MC}} = 200$ replications, one-sided $\alpha = 0.05$ test. True $R_* = 0.00$ (null) and $R_* = 0.10$ (three interaction families). Entries report mean $\hat{R}_*$ and rejection rate (%).

| Method ($B = 256$ trainings) | Null ($R_*=0$) | Diffuse Deg-2 ($R_*=0.10$) | Sparse Deg-2 ($R_*=0.10$) | Pure Deg-3 ($R_*=0.10$) |
|---|---:|---:|---:|---:|
| **OptContrast ($s^*=22, R=4$)** | $+0.001$ (4%) | $+0.101$ (58%) | $+0.100$ (54%) | $+0.095$ (56%) |
| **OptContrast ($s^*=22, R=2$)** | $-0.000$ (6%) | $+0.098$ (46%) | $+0.097$ (44%) | $+0.095$ (44%) |
| SeedContrast ($s=16, R=2$) | $-0.001$ (6%) | $+0.097$ (22%) | $+0.098$ (24%) | $+0.146$ (35%) |
| SingleSwap ($s=1, R=2$) | $-0.164$ (6%) | $-0.073$ (7%) | $-0.111$ (6%) | $+0.171$ (8%) |
| CompHalf ($s=32, R=2$) | $-0.000$ (6%) | $+0.102$ (80%) | $+0.104$ (84%) | $-0.000$ (6%) |
| Saunshi23-Debiased (slice-adapted, centered) | $+0.149$ (5%) | $+0.216$ (6%) | $+0.342$ (8%) | $+0.239$ (6%) |
| RidgeDM-HeldOut (CV ridge + replicated eval) | $+0.356$ (100%) | $+0.492$ (100%) | $+0.492$ (100%) | $+0.483$ (100%) |

Additional E4 check at $B = 512$ ($M = 32, R = 4, s^* = 22$, 300 MC runs, diffuse deg-2, true $\sigma^2 = 0.25, \operatorname{Var}(f) = 1.00, R_* = 0.10, R_{\mathrm{add}}^2 = 0.90$): $\hat{\sigma}^2 = 0.2489 \pm 0.0176$, $\widehat{\operatorname{Var}}(f) = 1.0026 \pm 0.1428$, $\hat{R}_* = 0.1014 \pm 0.0430$ (**87.7% power**), and $\hat{R}_{\mathrm{add}}^2 = 0.8961 \pm 0.0477$.

### 3.3 Gate G0 Decision
- **Claimed contribution tested:** Coherence, identifiability, and non-vacuity of estimating/testing $R_*$ on $\binom{[d]}{k}$ via replicate-debiased large-exchange contrasts.
- **Evidence produced:** Exact Eberlein spectral derivation, exact verification of seed table, exact odd-degree blind-spot witness, optimal-scale $s^*$ and replicate-allocation $R^*$ derivations, and 200–300-run E4 toy benchmarks.
- **Failed checks / unresolved threats:** None fatal; two bounded caveats (ratio instability near $\operatorname{Var}(f)=0$; quartet floor $M \ge 16$ under heavy-tailed sparse interactions) plus explicit refinement from seed $(s=k/4, R=2)$ to $(s^*, R^*)$.
- **Decision:** **`GO`** (with Phase-0 refinements explicitly tracked against seed ablations).
- **Downstream consequence:** Proceed to Gate G1 (verified below) and Phase 2 enabling formalization.

---

## 4. Verified Prior Art and Nearest-Neighbor Map (Phase 1 & Gate G1)

### 4.1 Search Strings Across Neighboring Vocabularies
1. TDA & Datamodels: `"Understanding Influence Functions and Datamodels via Harmonic Analysis" Saunshi`; `"Datamodels: Predicting Predictions from Training Data" Ilyas`; `"TRAK: Attributing Model Behavior at Scale" Park`; `"Tensor Network Datamodels" Heidari`; `"interaction-aware" "training data attribution"`; `"non-additive" OR "additivity" "training data attribution" OR "datamodels"`.
2. Boolean Slices & Property Testing: `"Low-Degree Testing Over Boolean Slices" Amireddy`; `Filmus 2016 "Orthogonal basis for functions over a slice of the Boolean hypercube"`; `"Johnson scheme" "eigenvalues" "Eberlein" variance decomposition`; `"testing linearity" OR "distance to linear" "L2" "real-valued" Boolean hypercube OR slice`.
3. Functional ANOVA / Global Sensitivity / Game-Theoretic Interactions: `"Estimating Mean Dimensionality" Owen 2006`; `"Variance components and generalized Sobol" Owen 2013`; `"Sobol" "noisy" OR "stochastic" "replicates" unbiased variance estimator`; `"Data Banzhaf" Wang Jia`; `"Faith-Shap" Tsai`; `"Shapley Taylor" Sundararajan`.
4. Benchmarks & Data: `"MadryLab/datamodels-data" "README" OR "s3://" "cifar"`.

### 4.2 Compact Evidence Ledger

| ID | Claim or need | Source | Exact supporting location | Verification status | Implication |
|---|---|---|---|---|---|
| L1 | Direct prior art estimating linear datamodel residual $B_{\ge 2}$ without fitting a datamodel | Saunshi, Gupta, Braverman, & Arora (ICLR 2023), `arXiv:2210.01072` | `efficientprocedure.tex` (Thm 4.2 / `thm:residual_est`), `table/algo1.tex`, `appendix_experiments.tex`, `table/table1.tex` | **E3** (LaTeX source inspected) | **#1 prior-art collision.** Uses 2-point noise stability + Vandermonde inversion ($O(1/\varepsilon^3)$, no $B_0/B_1$ cancellation, 36k models on CIFAR-10). Must be our primary published baseline. |
| L2 | Low-degree testing over Boolean slices (seed citation) | Amireddy, Behera, Srinivasan, Sudan, & Willumsgaard (Aug 2026), `arXiv:2608.21730` | `main.tex`, Sec 1.1, Thm 1.1 (`thm:ldt-slices`) | **E3** (LaTeX source inspected) | Noiseless Hamming-distance tester $f:\{0,1\}^n_{n/2} \to G$ with $\exp(d^{O(1)})$ queries. Different metric ($L^2$ vs. Hamming), noiseless vs. stochastic, qualitative vs. quantitative. |
| L3 | Nonlinear datamodels motivating upfront non-additivity audit (seed citation) | Heidari, Arefin, Jaburi, & Rabusseau (Oct 2026), `arXiv:2610.24721` | `main__3_.tex`, Abstract & Sec 1 | **E3** (LaTeX source inspected) | Shows linear datamodels miss data interactions and introduces TNDMs. Strong real-world motivation for a cheap pre-fit test of $R_*$. |
| L4 | Orthogonal basis & Johnson scheme eigenspaces on Boolean slice (seed citation) | Filmus (2016), *Electron. J. Combin.* 23(1):P1.23, `arXiv:1406.0142` | Abstract & Johnson/Kneser eigenspace decomposition | **E2/E3** | Mathematical foundation for $L^2(\binom{[d]}{k}) = \bigoplus_\ell V_\ell$ and Eberlein eigenvalues. |
| L5 | Second-order interaction-aware group influence functions | Heo et al. (May 2026), `arXiv:2605.15675` | arXiv abstract & summary | **E2** | Confirms active 2026 TDA push beyond additivity; motivates upfront non-additivity testing. |
| L6 | Linear datamodels framework & CIFAR-10 benchmark | Ilyas et al. (ICML 2022), `arXiv:2202.00622`; `MadryLab/datamodels-data` | Paper & GitHub README | **E2** | Defines linear datamodels & noise ceiling; S3 bucket is requester-pays without quartets or per-mask replicates. |
| L7 | Scalable additive TDA (TRAK) | Park et al. (ICML 2023), `arXiv:2303.14186` | Paper summary | **E2** | Primary scalable additive TDA method whose upper bound is $R_{\mathrm{add}}^2$. |
| L8 | Functional ANOVA mean dimensionality & variance components | Owen (2006, *JASA* 101:712–721; 2013, *SIAM/ASA J. UQ* 1:19–41) | Primary journal citations | **E2** | Establishes functional ANOVA contrasts on independent product spaces; does not treat Johnson slice or massive-$d$ retraining. |
| L9 | Replicated Sobol estimators for noisy simulators | Tissot & Prieur (2015); Gilquin et al. (2019); `arXiv:1804.00766` | Literature summaries | **E2** | Replicated Monte Carlo debiasing for stochastic simulators on product cubes; does not target dimension-free $R_*$ on $J(d,k)$. |
| L10 | Interaction attribution indices & stochastic data valuation | Dhamdhere et al. (2020, `arXiv:1902.05622`); Tsai et al. (2023, `arXiv:2203.00870`); Wang & Jia (2023, `arXiv:2205.15466`) | arXiv metadata & abstracts | **E2** | Estimate individual/interaction attribution values ($O(d)$ or $O(d^2)$), not $O(1)$-budget total non-additive variance $R_*$. |
| L11 | Exact spectral formulas, blind-spot witness, & toy benchmark | Phase-0 Python verification (in memory) | Section 3.2 of this plan | **E4** | Confirms seed table, $s^*$ ratio $1.105$, $R^*$ budget reduction ($5.7\times$), and massive power advantage over Saunshi23 & Ridge-HeldOut. |

### 4.3 Nearest-Neighbor Prior-Art Table

| Source | Target | Observation regime | Method | Guarantee or inference | Evidence | Remaining gap | Direct-hit risk |
|---|---|---|---|---|---|---|---|
| **Saunshi et al. (ICLR 2023, `2210.01072`)** | Linear datamodel residual $B_{\ge 2} = R_*$ | Product cube $\mathcal{B}_p$ (theory); fixed-size slice $5\text{k}/10\text{k}$ (CIFAR-10 exp), 10-seed average | 2-point noise stability $h(\rho)$ at $0, \rho, 2\rho, 1$ + Vandermonde NNLS | $O(1/\varepsilon^3)$ concentration (Thm 4.2); no finite-sample CI or exact noise debiasing | **E3** | No degree-0/1 cancellation ($B_1$ leaks into variance); $O(1/\varepsilon^3)$ rate; degree-truncation bias; product-cube theory mismatch | **HIGH** (must benchmark head-to-head and clearly beat) |
| **Amireddy et al. (Aug 2026, `2608.21730`)** | Hamming proximity to degree-$d$ polynomials over $\mathbb{F}$/Abelian $G$ | Noiseless oracle on balanced slice $\{0,1\}^n_{n/2}$ | $\exp(d^{O(1)})$-query random cube embedding test | Completeness $1$, soundness $\Omega(\varepsilon)$ in Hamming distance | **E3** | Noiseless only; Hamming not $L^2$ variance; qualitative accept/reject, no quantitative $R_*$ estimation | **LOW** |
| **Heidari et al. (Oct 2026, `2610.24721`)** | Full nonlinear subset function $f(S)$ | Observed random subsets | Low-rank Tensor Network Datamodels (TT / CP) | Low-rank expressivity proofs; empirical $R^2$/NMSE | **E3** | Fits full surrogate; does not provide a cheap $O(1)$ pre-fit diagnostic test for $R_*$ | **LOW** (complementary motivator) |
| **Ilyas et al. (ICML 2022, `2202.00622`)** | Linear datamodel weights $b \in \mathbb{R}^N$ & LDS | Fixed-size slice ($\alpha \in \{10\%, 20\%, 50\%, 75\%\}$), i.i.d. masks | Sparse Lasso regression ($300\text{k}$–$1.5\text{M}$ models) | Empirical $R^2$ vs. noise ceiling | **E2** | Requires massive retraining ($O(s_0 \log N)$ to $O(N)$) to fit $b$; cannot separate estimation error from $R_*$ at small $B$ | **LOW-MED** |
| **Owen (2006, 2013) & Noisy Sobol (Tissot & Prieur 2015)** | Functional ANOVA variance components & mean dimension | Independent product inputs (continuous/hypercube), replicated runs | Saltelli matrix swaps / replicated Sobol contrasts | Unbiased variance components; CLT | **E2** | Requires product independence (not fixed-size slice $J(d,k)$); standard total-effect estimation scales with $d$ | **MEDIUM** (conceptual ancestor; must cite cleanly) |
| **Bae et al. (NeurIPS 2022, `2209.05364`)** | Discrepancy between influence functions and LOO retraining | Single-point removal + Hessian/PBRF analysis | 5-term decomposition into PBRF + optimization gaps | Analytical decomposition + empirical attribution audits | **E2** | Studies LOO approximation error of gradient influence functions, not slice-wide additivity ceiling $R_*$ | **LOW** |
| **Faith-Shap (Tsai et al. 2023) / Shapley-Taylor (2020) / Heo et al. (2026)** | Explicit interaction indices $\phi_T$ or pairwise group influence | Coalition games or 2nd-order gradient expansions | Polynomial regression / Hessian-vector products | Axiomatic uniqueness / local 2nd-order Taylor error | **E2** | Estimates *which* specific pairs interact ($O(d^2)$ or local Taylor), not global non-additive variance $R_*$ under full retraining | **LOW** |

### 4.4 Source-Backed Novelty Statement and Strongest Baselines
- **What is NOT novel:** Asking whether a linear datamodel has small residual error without training the datamodel (Saunshi et al., 2023), orthogonal eigenspace decompositions on the Boolean slice (Filmus, 2016), replicate cross-products for noise-free variance estimation (classical ANOVA / noisy Sobol literature), and the empirical observation that neural TDA exhibits non-additivity (Ilyas et al., 2022; Heidari et al., 2026).
- **What IS genuinely novel:** Constructing an exact degree-0/degree-1-annihilating second-order exchange-contrast design natively on the fixed-size Boolean slice $J(d, k)$ with a provably minimax-optimal exchange scale $s^*$ ($\pm 5.9\%$ worst-case distortion across *all* nonlinear degrees $\ell \ge 2$ without truncation) and budget-optimal replicate allocation $R^*$, thereby breaking Saunshi et al.'s $O(1/\varepsilon^3)$ Vandermonde bottleneck down to $O(1/\varepsilon^2)$ invariant to $\|b\|$ and delivering a finite-sample calibrated three-way decomposition ($\operatorname{Var}(Y) = W_1 + R_* + \sigma^2$) at hundreds of trainings.
- **Strongest published incumbent:** Replicate-debiased, mean-centered slice adaptation of **Saunshi et al. (ICLR 2023)**.
- **Strongest simple baselines:** (1) Replicate-debiased **OLS lack-of-fit ANOVA** (exact when $B > 2d$), (2) **CV-Ridge / Sparse-Lasso linear datamodel with replicated held-out residual**, and (3) **Single-swap ($s=1$)** and **Complementary-half ($s=k/2$)** exchange contrasts (ablations).

### 4.5 Gate G1 Decision
- **Claimed contribution tested:** Existence of a consequential, defensible gap after live E3 verification of nearest neighbors.
- **Evidence produced:** E3 inspection of Saunshi et al. (2023), Amireddy et al. (2026), and Heidari et al. (2026), plus E4 head-to-head toy separation showing 6–8% vs. 54–58% power against slice-adapted Saunshi et al. at $B=256$.
- **Unresolved threats:** Must verify in Phase 4 that no tuned variant of Saunshi et al. (e.g., optimal $\rho$ grid or variance-reduced control variates) closes the gap.
- **Decision:** **`GO`**.
- **Downstream consequence:** Proceed to Phase 2 (minimum enabling formalization) and Gate G2.

---

## 5. Impact Thesis and Skeptical-Referee Test

1. **Why the problem matters:** Modern TDA workflows routinely spend tens of thousands of GPU-hours fitting linear datamodels, TRAK ensembles, or gradient influence caches only to find poor counterfactual fidelity on hard or boundary test points. Knowing *beforehand* whether failure stems from (a) retraining stochasticity $\sigma^2$, (b) finite-sample estimation error in $\hat{b}$, or (c) irreducible higher-order data interactions $R_*$ directly determines whether to collect more seeds, improve the additive estimator, or switch to nonlinear TDA (such as TNDMs or group-interaction methods).
2. **What changes if the method works:** Practitioners gain a drop-in, $O(1)$-budget pre-attribution audit (hundreds of retrainings, independent of $d = 50{,}000$) that outputs a valid confidence interval on the **additive attribution ceiling** $R_{\mathrm{add}}^2$ alongside exact $\sigma^2$ and $\operatorname{Var}(f(S))$ estimates, replacing ad-hoc guesswork or 36,000-model noise-stability sweeps.
3. **Who would use or cite it:** Researchers in training-data attribution (datamodels, TRAK, influence functions, Data Shapley/Banzhaf), data curation/selection for vision and language models, sensitivity analysis for stochastic simulators, and statistical experimental design on combinatorial domains.
4. **Why a simpler incumbent is insufficient:** Regression-based datamodels (ridge/Lasso/OLS) either require $B > 2d$ models (impossible at $d = 50{,}000$) or confound finite-sample shrinkage bias $\|\hat{b} - b\|_\Sigma^2$ with true non-additivity $R_*$ (giving 100% false-positive rates under $H_0$ in Phase-0 testing). Saunshi et al. (2023) is dimension-free, but its 2-point correlation estimator fails to cancel $B_0$ and $B_1$, inflating variance by $O(1/\rho^2)$ and forcing $O(1/\varepsilon^3)$ scaling.
5. **Why the contribution is not merely a combination:** Canceling degree-0/1 on a *fixed-size slice* without product independence, identifying the universal minimax exchange scale $s^* = \min(\lfloor k/2\rfloor, \operatorname{round}(\frac{2}{3}k(1-p)))$ that simultaneously eliminates all blind spots and compresses spectral distortion across all degrees $\ell \ge 2$ to $1.105\text{–}1.125$, and deriving the budget-optimal replicate allocation $R^*$ jointly create a new capability (tight quantitative $R_*$ estimation at $O(1/\varepsilon^2)$) that neither Johnson-scheme combinatorics nor Saunshi's noise-stability estimator nor replicated Sobol designs achieves alone.
6. **Most damaging plausible referee paragraph:**
   > *"The problem of estimating linear datamodel residual error without training the datamodel was already introduced and studied on CIFAR-10 by Saunshi et al. (ICLR 2023). The authors' second-order exchange contrast is a neat variance-reduction trick from factorial ANOVA, and its spectral analysis on the Boolean slice follows directly from known Eberlein polynomials of the Johnson scheme (Filmus, 2016). Moreover, the method still requires structured retraining of hundreds of models from scratch (so it cannot reuse existing i.i.d. datamodel caches like MadryLab's S3 dataset), and on noisy deep neural networks, the $\pm 6\%$ spectral interval plus retraining variance may still be too wide to guide practical TDA decisions on individual test examples."*
7. **Evidence needed to answer it:**
   - **Against the "minor variance trick over Saunshi 2023" critique:** Demonstrate across full Phase-4 simulations and CIFAR-10 experiments not a 10% tweak, but a **5×–20× retraining-budget reduction** (order-of-magnitude phase shift from $O(1/\varepsilon^3)$ to $O(1/\varepsilon^2)$ invariant to $\|b\|$), plus exact Type-I error control where Vandermonde and ridge baselines break down.
   - **Against the "retraining cost / noisy deep nets" critique:** Demonstrate on CIFAR-10 (both fast frozen-feature MLP probes and small CNN / ResNet-9 FFCV runs, at $B \le 512$–$1{,}024$ models) a crisp, reproducible empirical finding: for example, quantifying how much of the margin-dependent failure of linear datamodels (reported in Ilyas et al., 2022 and Saunshi et al., 2023) is genuinely non-additive ($R_*$) versus irreducible SGD variance ($\sigma^2$), and showing strong correlation between our cheap $B=512$ audit and the actual gain of nonlinear vs. linear datamodels (e.g., TNDM or quadratic surrogate) on held-out subsets!

### 5.1 Impact-Dimension Audit Table (Initial Planning Stage)

| Dimension | Initial score (0–3) | Basis / status |
|---|---|---|
| Problem importance | 2 | Clear field value for TDA, data valuation, and nonlinear datamodel triage (E3) |
| Novelty after prior art | 2 | Defensible new layer solving Saunshi et al.'s (2023) $O(1/\varepsilon^3)$ & $B_1$-leakage bottleneck on $J(d, k)$ (E3/E4) |
| Mechanism or insight | 3 (hypothesis; 2 verified) | Sharp, falsifiable mechanism (degree-0/1 annihilation + minimax Eberlein ratio $1.105$ + $R^*$ variance tradeoff; E4 toy verified) |
| Empirical advantage | `UNTESTED` | Pending Gate G3 multi-regime simulation |
| Applied value | `UNTESTED` | Pending Gate G4 CIFAR-10 empirical study |
| Generality | 2 | Applies to any fixed-size subset learning problem, arbitrary $d$ (examples or groups), any scalar model metric |
| Credibility | 2 | Clean identification, E4 Phase-0 checks passed; caveats (granularity, ratio screening, seed independence) explicitly bounded |
| Paper coherence | 2 | Single crisp question ("How much can additive TDA ever explain?"), cleanly cut of decorative extensions |

---

## 6. Dependency Graph and Gate Map

### 6.1 Phase Dependency Graph

```text
[CLEARED] G0 Fatal viability (GO)
  -> [CLEARED] G1 Prior-art & novelty triage (GO)
      -> [ACTIVE] Phase 2: Minimum enabling formalization (WP-2.1, WP-2.2, WP-2.3)
          -> G2 Enabling formalization gate
              -> [DORMANT UNTIL GATE G2] Phase 3: Prototype & correctness ladder (WP-3.1, WP-3.2)
                  -> [DORMANT UNTIL GATE G2] Phase 4: Simulation-first falsification (WP-4.1, WP-4.2, WP-4.3)
                      -> G3 Simulation engine gate
                          -> [DORMANT UNTIL GATE G3] Phase 5: Applied CIFAR-10 study (WP-5.0 [read-only], WP-5.1, WP-5.2, WP-5.3)
                              -> G4 Applied-value gate
                                  -> [DORMANT UNTIL GATE G4] Phase 6: Impact reassessment (WP-6.1)
                                      -> G5 Theory-investment gate
                                          -> [DORMANT UNTIL GATE G5] Phase 7: Evidence-earned theory (WP-7.1, WP-7.2)
                                              -> [DORMANT UNTIL GATE G5] Phase 8: Paper & venue stress test (WP-8.1)
                                                  -> G6 Submission-case gate
```

*(Note: Read-only data-access feasibility check WP-5.0 may optionally run in parallel with Phase 3 without inspecting outcome patterns or tuning hyperparameters.)*

### 6.2 Project-Specific Gate Register

| Gate | Question | Evidence required | `GO` condition | `PIVOT` condition | `INCREMENTAL-ONLY` condition | `KILL` condition |
|---|---|---|---|---|---|---|
| **G0** Fatal viability | Is the estimand and contrast design coherent and identifiable? | Phase-0 symbolic + E4 numerical witnesses (`Sec 3`) | **PASSED (GO):** No fatal flaw; exact Eberlein formula & toy separation verified | N/A (already cleared; $s^*, R^*$ promoted as refinements) | N/A | N/A |
| **G1** Novelty & impact | Does a consequential gap remain after E3 prior-art check? | E3 inspection of Saunshi (2023), Amireddy (2026), Heidari (2026), Filmus (2016) (`Sec 4`) | **PASSED (GO):** Clear $O(1/\varepsilon^2)$ + exact $B_0/B_1$ cancellation gap vs. Saunshi (2023) | N/A | N/A | N/A |
| **G2** Enabling formalization | Is the estimator, spectral calibration, $R^*$ rule, and CI procedure completely specified and unit-tested? | Formal spec doc (`docs/enabling_spec.md`), exact Eberlein solver, unit-test suite (`pytest`) | All finite-sample formulas exact; Type-I error $\in [0.035, 0.065]$ on noiseless & Gaussian null; spectral bounds match brute-force exact enumeration on $d=12, k=6$ to $10^{-10}$ | Need narrower inference scope (e.g., quartet bootstrap required over normal CLT for small $M$) | Method reduces to a minor tuning tweak of Saunshi (2023) | Unfixable variance/bias flaw or uncalibrated Type-I error ($> 0.08$ at $\alpha=0.05$) |
| **G3** Simulation engine | Does our design beat fair strong baselines for the claimed reason across mechanisms? | Preregistered 10-DGP suite (`reports/g3_sim_memo.md`) with 95% CIs, ablations, & crossover maps | Achieves $\ge 80\%$ power at $\le 0.5\times$ the retraining budget of **every** fair dimension-free baseline (incl. optimized Saunshi23) when $R_*/\operatorname{Var}(f) = 0.10$ across $\ge 2$ interaction families, with Type-I error $\in [0.03, 0.07]$ and relative bias of $\hat{R}_*$ within $\pm 10\%$ | Wins decisively only in high-$d$ ($d \ge 256$) or large-$\|b\|$ regimes while OLS-LOF wins at small $d$ ($d \le 64$) (clean crossover story) | Advantage $< 1.5\times$ budget, fragile to tuning, or vanishes against an improved Saunshi control variate | Fails 80% power at $0.5\times$ budget across $\ge 2$ families, or Type-I error breaks under realistic noise/sparsity |
| **G4** Applied value | Does the audit yield a credible, actionable scientific finding on CIFAR-10? | Data audit, known-result replication, placebos, frozen-probe + CNN/ResNet-9 results (`reports/g4_app_memo.md`) | (1) Replicates null placebo ($\hat{R}_* \approx 0$ on linear ridge probe with known truth), (2) replicates Ilyas/Saunshi margin-vs-linearity relationship, (3) separates $R_*$ from $\sigma^2$ at $B \le 1{,}024$ models with CI width $\le 0.15$ on $R_{\mathrm{add}}^2$, AND (4) $\hat{R}_*$ predicts actual nonlinear-over-linear datamodel gain (Spearman $\rho \ge 0.5$ across test points) | Strong actionable finding holds for group-level attribution or frozen-feature MLPs, while full ResNet-9 SGD noise limits single-point power to aggregate/subgroup averages | Merely reproduces qualitative margin plot from Saunshi (2023) with no new diagnostic insight | Fails placebo check, $\sigma^2$ swamps signal across all realistic models, or $\hat{R}_*$ fails to predict nonlinear datamodel gains |
| **G5** Theory investment | Will formal theory secure a surviving load-bearing claim? | Updated impact table + proof target & source map (`reports/g5_theory_gate.md`) | **`GO-THEORY`:** Targeted minimax spectral theorem + non-asymptotic U-statistic concentration + lower-bound contrast vs. 2-point noise stability secures positioning (`GO-WRITE` if empirical evidence already suffices) | Narrower theorem tied to surviving regime | Only decorative theorems remain | Theory would merely compensate for weak G3/G4 evidence |
| **G6** Submission case | Is the consolidated project coherent at NeurIPS / ICML / JMLR level? | Full referee audit, reproducibility verification, venue-fit review (`reports/g6_submission_memo.md`) | Strong field-paper candidate: all core impact scores $\ge 2$, zero blockers, full artifacts reproducible from clean VM | Reframe for statistical experimental design / UQ venue (e.g., JASA / SIAM JUQ) | Publishable only as short workshop/note below user bar | Central story fails skeptical-referee stress test |

---

## 7. Phase-by-Phase Execution Program

### Phase 2: Minimum Enabling Formalization
- **Status:** **`ACTIVE`** (current phase; immediately executable on VM).
- **Purpose and scientific question:** Lock down the exact mathematical definitions, finite-sample unbiased estimators, minimax spectral constants, optimal replicate allocation rule $R^*$, and valid confidence-interval procedures required to implement and honestly falsify the method.
- **Prerequisites:** Cleared G0 and G1 (already met).
- **Deliverables:** `docs/enabling_spec.md`, `src/spectral.py`, `src/estimators.py`, `tests/test_enabling.py`, `reports/g2_enabling_memo.md`.
- **Gate G2 criteria:** As listed in Section 6.2.
- **Compute and data needs:** CPU only, $< 2$ GB RAM, $< 5$ minutes runtime.
- **Risks and recovery:** Numerical overflow in large binomial coefficients $\binom{d}{r}$ when $d = 50{,}000$; recover by computing normalized Eberlein polynomials via log-gamma / hypergeometric recurrence or exact asymptotic + finite-correction routines validated against `math.comb` for $d \le 2{,}000$.

#### Atomic Work Packages (Phase 2)

```text
WP ID and title: WP-2.1 Exact & Large-d Eberlein Spectral Engine and Minimax Scale Rule
Status: ACTIVE
Gate served: G2
Objective: Implement numerically stable exact and large-d evaluation of normalized Eberlein eigenvalues mu_l(d, k, r) and contrast weights lambda_l(d, k, s) on J(d, k), plus minimax scale selection s* and exact sandwich constants [lambda_min, lambda_max, lambda_mid].
Why this changes a decision: Guarantees that point estimates R_hat_* and spectral sandwich intervals are mathematically exact at small d and numerically overflow-free at CIFAR-10 scale (d = 50,000).
Inputs: Phase-0 formulas from research_idea.md Section 2.1; Filmus (2016) Johnson-scheme spectrum.
Preconditions: Python 3.10+ environment with numpy, scipy, pytest.
Actions:
  1. Implement `src/spectral.py` with:
     (a) `eberlein_norm_exact(d, k, r, l)` using exact integer/log-space ratios for d <= 5000 and hypergeometric 3-term recurrence / Hahn representation for arbitrary d up to 10^6;
     (b) `contrast_eigenvalues(d, k, s, l_max=None)` returning lambda_l = 4 - 8*mu_l(s) + 4*mu_l(2s);
     (c) `select_optimal_scale(d, k)` computing both the analytic rule s* = min(k//2, round(2/3 * k * (1 - k/d))) and exact grid verification over candidate s near s*, outputting (s_opt, lambda_min, lambda_max, lambda_mid, worst_rel_bias);
     (d) `walsh_cube_eigenvalues(d, k, s)` for the 2^3 block ablation.
  2. Write `tests/test_spectral.py` verifying:
     (a) Exact match (< 1e-12) against brute-force enumeration of ALL C(12, 6) = 924 subsets for d=12, k=6 on degree-0, 1, 2, 3, 4 eigenfunctions;
     (b) Exact match to 5 decimals against seed table (d=32, 128, 512) and zero odd-degree eigenvalues at s=k/2;
     (c) Overflow-free execution and convergence to asymptotic limit 4[1 - 2(1-2tau)^l + (1-4tau)^l] at d = 50,000, k = 25,000.
  3. Generate `docs/spectral_table.csv` covering d in {32, 64, 128, 512, 5000, 50000} and p in {0.1, 0.2, 0.25, 0.5}.
Outputs and exact paths: src/spectral.py, tests/test_spectral.py, docs/spectral_table.csv.
Verification: `pytest -q tests/test_spectral.py` exits 0; brute-force error < 1e-12; d=50,000 runs in < 2s with no NaN/Inf.
Scientific pass rule: For all d >= 64 and p in [0.25, 0.5], optimal s* yields lambda_max / lambda_min <= 1.15 and lambda_min >= 3.50; for p = 0.1, lambda_min >= 2.30 with zero blind degrees.
Scientific fail rule: Any degree l >= 2 has lambda_l(s*) < 1.0 or numerical instability appears at d = 50,000.
Gate consequence: Blocks WP-2.2 and Gate G2 if failed.
Dependencies: None.
Can run in parallel with: WP-2.2 (interface agreement first).
Compute, RAM, and expected runtime: 1 CPU core, < 0.5 GB RAM, < 2 minutes.
Likely trap: Direct `math.comb(50000, 16666)` overflows floats if converted before dividing.
Recovery action: Compute term ratios in log-space (`scipy.special.gammaln`) with log-sum-exp sign tracking, or use the exact falling-factorial representation of Hahn/Eberlein polynomials in `mpmath`/log-space.
```

```text
WP ID and title: WP-2.2 Enabling Formalization of Estimators, Inference, and Optimal Replicate Allocation R*
Status: ACTIVE
Gate served: G2
Objective: Specify and implement the complete three-way variance decomposition estimator (sigma^2, Var(f), R_*, R^2_add), quartet-level inference (Student-t, quartet BCa/percentile-t bootstrap, and Fieller/delta CIs for R^2_add), and two-stage pilot-to-main allocation rule for R* subject to M >= 16.
Why this changes a decision: Prevents invalid CIs, ratio blow-up on constant test points, and post-hoc tuning before simulations start.
Inputs: src/spectral.py (WP-2.1); Phase-0 variance derivations in research_idea.md Section 2.1.
Preconditions: WP-2.1 interface finalized.
Actions:
  1. Write `docs/enabling_spec.md` explicitly declaring:
     (a) Unit of analysis, granularity distinction (example-level d=N vs. group-level d), and unconditional vs. fixed-init estimand f(S);
     (b) Exact finite-sample unbiased U-statistic formulas for Q_hat_R, sigma^2_hat, Var_hat(f(S)), and spectral sandwich [R_hat_L, R_hat_U] = [Q_bar / lambda_max, Q_bar / lambda_min];
     (c) Exact variance formula Var(Q_bar) = (4/B)[R Var(D_0^2) + 16 sigma^2 E[D_0^2] + 32 sigma^4/(R-1)] and practical R* rule (pilot 15% of budget with R_0=2 to estimate sigma^2 and Var(D_0^2), set R* = clip(round(1 + sqrt(32 sigma^4 / max(Var(D_0^2), eps))), 2, floor(B_rem / (4 * M_min))) with M_min = 16);
     (d) Screening rule for R^2_add: compute R^2_add CI only when Var_hat(f) / SE(Var_hat(f)) > 2.0 (otherwise flag "near-constant systematic signal" and report unnormalized R_* only);
     (e) Exact specification of all baseline estimators (slice-adapted replicate-debiased Saunshi23, OLS-LOF, CV-Ridge/Lasso held-out, SingleSwap, CompHalf, 2^3 Walsh Cube) under strictly equal retraining budget B.
  2. Implement `src/estimators.py` containing all proposed and baseline estimators with unified API `fit_and_test(oracle_fn, d, k, budget_B, rng, **kwargs) -> dict`.
  3. Write `tests/test_estimators.py` testing:
     (a) Exact zero contrast (|Q_hat| < 1e-12) on arbitrary noiseless additive functions for every proposed & contrast estimator;
     (b) Exact budget accounting (total oracle calls <= B for every method, zero leakage);
     (c) Monte Carlo unbiasedness check (500 reps, d=64, k=32) for sigma^2_hat, Var_hat(f), and Q_bar within 3 MC SEs of analytic truth, plus Type-I error in [0.035, 0.065] at alpha=0.05 under Gaussian and heavy-tailed (t_5) noise.
Outputs and exact paths: docs/enabling_spec.md, src/estimators.py, tests/test_estimators.py.
Verification: `pytest -q tests/test_estimators.py` exits 0; all budget assertions pass; unbiasedness & null calibration checks pass.
Scientific pass rule: Exact zero on noiseless additive functions; unbiasedness within 3 MC SEs; empirical Type-I error in [0.035, 0.065] under both Gaussian and t_5 retraining noise.
Scientific fail rule: Any method exceeds budget B, exhibits systematic bias > 3 MC SEs, or yields Type-I error > 0.08 under null.
Gate consequence: Required for Gate G2 decision.
Dependencies: WP-2.1.
Can run in parallel with: None.
Compute, RAM, and expected runtime: 4 CPU cores, < 1 GB RAM, < 3 minutes.
Likely trap: Computing Var_hat(f) using naive sample variance of quartet means introduces positive bias from within-quartet correlation and noise.
Recovery action: Strictly use the cross-quartet U-statistic for (E[f])^2 and within-subset replicate U-statistic for E[f^2], as verified in Phase 0.
```

```text
WP ID and title: WP-2.3 Gate G2 Verification Memo & Preregistration Freeze
Status: ACTIVE
Gate served: G2
Objective: Compile all Phase-2 unit-test logs, spectral tables, and formal specifications into `reports/g2_enabling_memo.md`, freeze the Phase-4 simulation protocol config (`configs/sim_prereg.yaml`), and record the formal Gate G2 decision.
Why this changes a decision: Enforces preregistration of all thresholds, metrics, baselines, and seeds before any comparative simulation runs execute.
Inputs: docs/enabling_spec.md, docs/spectral_table.csv, pytest logs from WP-2.1 and WP-2.2.
Preconditions: WP-2.1 and WP-2.2 passed.
Actions:
  1. Run full test suite `pytest -v tests/` and save output summary to `reports/g2_enabling_memo.md`.
  2. Write `configs/sim_prereg.yaml` freezing DGP parameters, budget grids, seed ranges, TISCA-calibrated replication counts, primary/secondary metrics, and G3 pass/pivot/kill thresholds.
  3. Record explicit Gate G2 decision (GO / PIVOT / KILL) with checklist verification.
Outputs and exact paths: reports/g2_enabling_memo.md, configs/sim_prereg.yaml.
Verification: Config schema validates via `python -c "import yaml; yaml.safe_load(open('configs/sim_prereg.yaml'))"` and all Gate G2 criteria are explicitly checked off.
Scientific pass rule: All mechanical and scientific checks in WP-2.1 and WP-2.2 pass with zero unaddressed caveats.
Scientific fail rule: Any unresolved identification, budget-accounting, or Type-I calibration failure.
Gate consequence: Unlocks Phase 3 and Phase 4 if GO; halts or pivots otherwise.
Dependencies: WP-2.1, WP-2.2.
Can run in parallel with: None.
Compute, RAM, and expected runtime: 1 CPU core, < 0.5 GB RAM, < 2 minutes.
Likely trap: Leaving baseline hyperparameters (e.g., Saunshi rho-grid or Ridge lambda grid) unspecified until after seeing simulation curves.
Recovery action: Freeze exact baseline grids and tuning rules in `configs/sim_prereg.yaml` now, giving Saunshi23 its strongest fair configuration (mean-centered, replicate-debiased, plus an oracle-rho grid sensitivity check).
```

---

### Phase 3: Prototype and Correctness Ladder
- **Status:** **`DORMANT UNTIL GATE G2`**
- **Purpose and scientific question:** Verify end-to-end correctness of the simulation harness, synthetic DGP generators (with exact ground-truth $W_0, W_1, W_2, W_3, R_*$), baseline implementations, and pilot timing/memory before running full sweeps.
- **Prerequisites:** Gate G2 = `GO`.
- **Deliverables:** `src/dgps.py`, `src/runner.py`, `tests/test_dgps.py`, `results/pilot_smoke.parquet`, `reports/pilot_timing.json`.
- **Gate served:** Pre-G3 correctness check.
- **Compute and data needs:** 4–8 CPU cores, $< 4$ GB RAM, $< 15$ minutes.
- **Risks and recovery:** Monte Carlo error in normalizing synthetic DGP variances ($W_1, R_*$); recover by computing exact closed-form variances for degree-1/2/3 polynomials and validating empirical variance over $10^5$ draws within $1\%$.

#### Atomic Work Packages (Phase 3)

```text
WP ID and title: WP-3.1 Synthetic Slice DGP Library with Exact Ground Truth
Status: DORMANT UNTIL GATE G2
Gate served: G3
Objective: Implement the 10-scenario synthetic DGP ladder on J(d, k) in `src/dgps.py` with exact (or <0.5%-verified) ground-truth decomposition (W_1, R_*, R^2_add, sigma^2).
Why this changes a decision: Prevents false conclusions caused by miscalibrated synthetic signal-to-noise ratios or leaked degree-1 projections inside purported nonlinear terms.
Inputs: configs/sim_prereg.yaml, src/spectral.py.
Preconditions: Gate G2 = GO.
Actions:
  1. Implement orthogonalized DGP constructors on J(d, k) for all 10 ladder scenarios (Section 8.2): noiseless known-truth, Gaussian stochastic, pure null (dense & sparse b), baseline-favorable (small d with OLS-LOF; very sparse b with Lasso), proposed-favorable (large d, diffuse deg-2 & deg-3), crossover grid, heteroscedastic/heavy-tailed noise, realistic neural-proxy (logistic/MLP on synthetic blobs), degree-4+/threshold redundancy (min/max/AND/OR groups), and scaling (d up to 10,000).
  2. Write `tests/test_dgps.py` checking exact orthogonality of nonlinear components to V_0 + V_1 (< 1e-3 empirical R^2 of linear projection on 50k draws) and exact target R_* / Var(f) within 1.5%.
Outputs and exact paths: src/dgps.py, tests/test_dgps.py.
Verification: `pytest -q tests/test_dgps.py` passes all 10 DGPs.
Scientific pass rule: Every nonlinear DGP has true R_*/Var(f) within +/-0.005 of nominal target and zero accidental linear leakage.
Scientific fail rule: Any DGP exhibits linear leakage > 0.01 or variance miscalibration > 2%.
Gate consequence: Blocks WP-3.2 and Phase 4.
Dependencies: WP-2.3.
Can run in parallel with: WP-5.0 (read-only data check).
Compute, RAM, and expected runtime: 4 CPU cores, < 2 GB RAM, < 5 minutes.
Likely trap: Constructing quadratic/cubic interactions without subtracting their slice-exact degree-1 projection inflates W_1 and shrinks true R_*.
Recovery action: Analytically project out V_0 + V_1 using exact slice covariance Cov(X) = [k(d-k)/(d(d-1))](I - 11^T/d) and verify numerically.
```

```text
WP ID and title: WP-3.2 End-to-End Smoke Run, Pilot Timing, and TISCA Power Sizing
Status: DORMANT UNTIL GATE G2
Gate served: G3
Objective: Run a 20-replication smoke test of all methods across 4 core DGPs, measure wall time and peak RAM, and determine exact Monte Carlo replication count N_MC via power/precision analysis (so power estimates have SE <= 0.02, i.e., N_MC >= 400–500).
Why this changes a decision: Prevents under-powered simulation noise or runaway compute sweeps.
Inputs: src/dgps.py, src/estimators.py, configs/sim_prereg.yaml.
Preconditions: WP-3.1 passed.
Actions:
  1. Implement process-parallel runner `src/runner.py` with thread caps (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`), per-shard JSONL/Parquet checkpointing, and deterministic seed hashing.
  2. Run smoke test (`--n-mc 20 --subset core4`) and log wall time, peak RSS memory, and per-method budget compliance.
  3. Compute exact N_MC needed for binomial power SE <= 0.02 and RMSE relative SE <= 0.05; lock N_MC in `reports/pilot_timing.json`.
Outputs and exact paths: src/runner.py, results/pilot_smoke.parquet, reports/pilot_timing.json.
Verification: Schema check on `results/pilot_smoke.parquet` (zero NaNs, all methods present, oracle_calls <= B); peak RAM < 50% of VM RAM.
Scientific pass rule: Smoke run replicates Phase-0 qualitative separation (OptContrast > SeedContrast >> SingleSwap & Saunshi23 on deg-2/3; CompHalf fails deg-3).
Scientific fail rule: Crashes, NaNs, budget violations, or contradiction of Phase-0 toy numbers.
Gate consequence: Unlocks Phase 4 full simulation sweeps.
Dependencies: WP-3.1.
Can run in parallel with: WP-5.0.
Compute, RAM, and expected runtime: 4–8 CPU cores, < 2 GB RAM, < 10 minutes.
Likely trap: Nested BLAS threading inside Python multiprocessing causing CPU thrashing.
Recovery action: Set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` before importing numpy.
```

---

### Phase 4: Simulation-First Falsification
- **Status:** **`DORMANT UNTIL GATE G2`** (and WP-3.2 completion).
- **Purpose and scientific question:** Test decisively whether the proposed optimal exchange-contrast design achieves practical, mechanism-explained dominance over fair strong baselines across realistic interaction families, noise regimes, and crossover dimensions, while mapping its honest failure regions.
- **Prerequisites:** Gate G2 = `GO` and WP-3.2 passed.
- **Deliverables:** `results/sim_main.parquet`, `results/sim_crossover.parquet`, `results/sim_ablations.parquet`, `figures/fig_sim_*.png`, `reports/g3_sim_memo.md`.
- **Gate G3 criteria:** Exact numerical thresholds in Section 6.2 and Section 8.1.
- **Compute and data needs:** 8 CPU cores, $< 8$ GB RAM, ~1–3 hours total (checkpointed by DGP shard).
- **Risks and recovery:** If Saunshi et al. with an improved $\rho$ grid or variance-reduction control variate closes the gap on one regime, report it honestly and check whether the advantage remains decisive across the high-$\|b\|$ / small-$R_*$ / slice regimes before issuing Gate G3.

#### Atomic Work Packages (Phase 4)

```text
WP ID and title: WP-4.1 Decisive Multi-Regime Power & Estimation Sweep (DGPs 1–6)
Status: DORMANT UNTIL GATE G2
Gate served: G3
Objective: Run the preregistered equal-budget comparison across DGPs 1–6 (clean recovery, null, baseline-favorable, proposed-favorable, diffuse/sparse deg-2, deg-3, threshold/synergy) at N_MC = 400 replications.
Why this changes a decision: Directly evaluates the primary Gate G3 kill rule (80% power at <= 0.5x baseline budget at 10% non-additive variance across >= 2 interaction families).
Inputs: src/runner.py, src/dgps.py, src/estimators.py, configs/sim_prereg.yaml.
Preconditions: WP-3.2 passed.
Actions:
  1. Execute budget sweep B in {64, 128, 256, 512, 1024, 2048} across d in {64, 128, 1024}, p in {0.25, 0.5}, sigma^2 in {0.05, 0.25, 0.50}, and R_*/Var(f) in {0.0, 0.05, 0.10, 0.25}.
  2. Evaluate Proposed OptContrast (fixed R=2, fixed R=4, adaptive two-stage R*), SeedContrast (s=k/4), SingleSwap (s=1), CompHalf (s=k/2), 2^3 Walsh Cube, Saunshi23-Debiased (standard & tuned rho grids), OLS-LOF (where B > 2d), and CV-Ridge/Lasso Held-Out.
  3. Checkpoint per-DGP Parquet shards into `results/shards/` and merge to `results/sim_main.parquet`.
Outputs and exact paths: results/sim_main.parquet, results/sim_summary_main.csv.
Verification: Completeness script verifies 100% of (DGP, B, d, method, seed) tuples present with zero missing values.
Scientific pass rule: OptContrast achieves >= 80% power at <= 0.5x budget of every fair dimension-free baseline at R_*/Var(f) = 0.10 across >= 2 families, Type-I error in [0.03, 0.07], and R_* point-estimate bias within +/-10%.
Scientific fail rule: Fails the 0.5x budget threshold at 80% power or exhibits invalid Type-I error (> 0.07) on null DGPs.
Gate consequence: Core input to Gate G3.
Dependencies: WP-3.2.
Can run in parallel with: WP-4.2 (if CPU headroom permits).
Compute, RAM, and expected runtime: 8 CPU cores, < 6 GB RAM, 45–90 minutes.
Likely trap: Comparing methods at unequal total trainings (e.g., forgetting R multiplier in B = 4MR or pilot spend in adaptive R*).
Recovery action: Enforce strict oracle call counter inside `runner.py` that raises RuntimeError if any method exceeds B.
```

```text
WP ID and title: WP-4.2 Robustness, Misspecification, Crossover, and Scaling Suite (DGPs 7–10)
Status: DORMANT UNTIL GATE G2
Gate served: G3
Objective: Map crossover boundaries (where OLS-LOF or Sparse-Lasso beats OptContrast), stress-test heteroscedastic/heavy-tailed retraining noise and sparse heavy-tailed interactions, verify CI coverage for R_* and R^2_add, and measure runtime/memory scaling up to d = 50,000.
Why this changes a decision: Exposes honest loss regions and ensures valid inference under realistic neural-network noise pathologies before investing in CIFAR-10 GPU compute.
Inputs: src/runner.py, src/dgps.py, configs/sim_prereg.yaml.
Preconditions: WP-3.2 passed.
Actions:
  1. Run crossover grid over d in {16, 32, 64, 128, 256, 1024} and sparsity s_0 in {5, 20, d} to chart exact win/loss regions vs. OLS-LOF and Sparse-Lasso.
  2. Run noise/interaction stress tests: heteroscedastic sigma^2(S) varying 4x across S, Student-t_4 heavy-tailed noise, and extreme sparse interactions (1 single active pair among d=128) to test Student-t vs. quartet bootstrap CI coverage (target 95% nominal).
  3. Run scaling benchmark at d in {128, 1024, 10000, 50000} verifying O(1) statistical efficiency and runtime/RAM footprint.
  4. Run mechanism ablations isolating: (i) s* vs. s=k/4 vs. s=1 vs. s=k/2, (ii) adaptive R* vs. R=2, and (iii) 2^3 Walsh Cube vs. quartet.
Outputs and exact paths: results/sim_crossover.parquet, results/sim_ablations.parquet.
Verification: All shards complete; zero unhandled exceptions at d = 50,000.
Scientific pass rule: Quartet bootstrap / Student-t achieves 92%–97% coverage across homoscedastic & heteroscedastic noise; scaling at d=50,000 matches d=128 power within 5%; ablations confirm each claimed mechanism drives its expected share of the gain.
Scientific fail rule: Coverage collapses below 85% under heteroscedastic or realistic sparse interactions with no valid bootstrap fix, or ablations show the gain comes from an artifact rather than the claimed mechanism.
Gate consequence: Core input to Gate G3.
Dependencies: WP-3.2.
Can run in parallel with: WP-4.1.
Compute, RAM, and expected runtime: 8 CPU cores, < 6 GB RAM, 30–60 minutes.
Likely trap: Sparse 1-pair interaction creates extreme zero-inflated skewness in Q_m, hurting symmetric normal CIs.
Recovery action: Document the exact kurtosis/sparsity boundary honestly and evaluate Studentized quartet bootstrap / empirical likelihood intervals.
```

```text
WP ID and title: WP-4.3 Adversarial Simulation Analysis and Gate G3 Memo
Status: DORMANT UNTIL GATE G2
Gate served: G3
Objective: Produce publication-grade diagnostic plots, tables, adversarial failure-region analysis, and a formal Gate G3 decision memo (`reports/g3_sim_memo.md`).
Why this changes a decision: Decides GO / PIVOT / INCREMENTAL-ONLY / KILL before spending GPU compute on CIFAR-10.
Inputs: results/sim_main.parquet, results/sim_crossover.parquet, results/sim_ablations.parquet, configs/sim_prereg.yaml.
Preconditions: WP-4.1 and WP-4.2 complete.
Actions:
  1. Generate figures: power vs. budget curves (with 95% MC CIs), bias/RMSE & spectral sandwich plots, crossover heatmap (d vs. B), ablation waterfall chart, and CI coverage table.
  2. Write `reports/g3_sim_memo.md` containing all 8 mandatory sections of `plan-contract.md` §4.4 (preregistered expectations, results, protocol deviations, strongest baseline's best case, our failure region, ablation evidence, practical effect sizes, and explicit Gate G3 verdict).
Outputs and exact paths: reports/g3_sim_memo.md, figures/fig_sim_power.png, figures/fig_sim_crossover.png, figures/fig_sim_ablations.png.
Verification: Every figure/table regenerates cleanly via `python scripts/make_sim_figures.py`; all numbers match parquet summaries.
Scientific pass rule: Gate G3 GO or scientifically meaningful PIVOT condition met on verified numbers.
Scientific fail rule: Gate G3 INCREMENTAL-ONLY or KILL condition triggered.
Gate consequence: Unlocks Phase 5 (Applied Study) only if GO or approved PIVOT; terminates otherwise.
Dependencies: WP-4.1, WP-4.2.
Can run in parallel with: None.
Compute, RAM, and expected runtime: 2 CPU cores, < 2 GB RAM, < 5 minutes.
Likely trap: Cherry-picking favorable d or sigma^2 cells while hiding small-d OLS-LOF win regions.
Recovery action: Explicitly feature the strongest baseline's best case and our exact loss region in the memo.
```

---

### Phase 5: Applied Study (CIFAR-10 & MadryLab Reference)
- **Status:** **`DORMANT UNTIL GATE G3`** *(except read-only feasibility audit WP-5.0, which may run earlier without outcome inspection).*
- **Purpose and scientific question:** Test whether our audit survives realistic neural-network training pathologies on CIFAR-10 and delivers a consequential, verifiable diagnostic finding: separating true non-additivity ($R_*$) from SGD noise ($\sigma^2$) across test-example difficulty, model nonlinearity (linear probe -> MLP -> CNN/ResNet-9), and granularity (groups vs. individual examples), and validating that our upfront $\hat{R}_*$ predicts actual nonlinear-over-linear datamodel gains.
- **Prerequisites:** Gate G3 = `GO` (or approved `PIVOT`).
- **Deliverables:** `reports/data_feasibility.md`, `results/cifar_probe_audit.parquet`, `results/cifar_cnn_audit.parquet`, `results/cifar_validation_gain.parquet`, `figures/fig_app_*.png`, `reports/g4_app_memo.md`.
- **Gate G4 criteria:** Exact numerical thresholds in Section 6.2 and Section 9.3.
- **Compute and data needs:** Frozen-feature probes run on CPU/single GPU in $< 30$ min; ResNet-9 FFCV runs (e.g., $B = 512$–$1{,}024$ models at ~15–30s/model on a modern GPU) take ~3–8 GPU-hours, shardable across GPUs or Google Colab workers with per-quartet checkpointing.
- **Risks and recovery:** High SGD variance $\sigma^2$ on individual CIFAR-10 test margins for ResNet-9; mitigate via optimal $R^* \in \{4, 6\}$, pooling/stratifying test points by margin decile, and comparing fixed-init vs. random-init decompositions explicitly.

#### Atomic Work Packages (Phase 5)

```text
WP ID and title: WP-5.0 Read-Only Data, Feature, and MadryLab Reference Feasibility Audit
Status: DORMANT UNTIL GATE G2 (optional read-only pre-check; NO outcome tuning)
Gate served: G4 (feasibility only)
Objective: Verify local/VM download of CIFAR-10, pre-extraction of frozen ResNet-18/CLIP embeddings, GPU timing for 1 FFCV/PyTorch ResNet-9 training run, and accessibility of published MadryLab Datamodels summary statistics (no tuning or outcome peeking).
Why this changes a decision: Confirms hardware feasibility and realistic per-model runtime before committing to Phase 5 budgets.
Inputs: Internet access (torchvision/PyTorch/HuggingFace/GitHub).
Preconditions: Gate G2 = GO.
Actions:
  1. Download CIFAR-10 (50,000 train, 10,000 test) into `data/raw/cifar10/` and verify SHA256 checksums.
  2. Extract and cache frozen ResNet-18 (or CLIP ViT-B/32) embeddings into `data/processed/cifar10_feats.npz` and verify shapes `(50000, D)` and `(10000, D)`.
  3. Benchmark 1 single training run of (a) Ridge/Logistic linear probe, (b) 2-layer MLP probe, and (c) small CNN / ResNet-9 on 25,000 examples; record wall time and peak VRAM/RAM.
  4. Document access terms for `MadryLab/datamodels-data` (AWS S3 requester-pays) and extract published CIFAR-10 linear datamodel benchmark metrics from Ilyas et al. (2022) and Saunshi et al. (2023) for external reference.
Outputs and exact paths: reports/data_feasibility.md, data/processed/cifar10_feats.npz.
Verification: Checksums match; feature arrays have zero NaNs; timing table complete.
Scientific pass rule: Frozen-feature probe runs in < 1s/model; small CNN/ResNet-9 runs in <= 60s/model on available GPU (or shardable Colab budget).
Scientific fail rule: Hardware cannot support >= 256 CNN trainings within practical compute budget (triggers pivot to frozen-feature MLP/small-CNN scope or Colab sharding).
Gate consequence: Informs Phase 5 compute plan; does not unlock Phase 5 (still gated on G3).
Dependencies: WP-2.3.
Can run in parallel with: WP-3.1, WP-3.2.
Compute, RAM, and expected runtime: 4 CPU cores (+ 1 GPU if available), < 8 GB RAM, < 15 minutes.
Likely trap: Accidentally inspecting test-point R_* patterns during feasibility check and cherry-picking test points.
Recovery action: Strictly freeze a stratified random test-point index list (`configs/cifar_test_indices.json`, e.g., 200 stratified points across margin deciles from a single baseline model) without inspecting contrast outputs.
```

```text
WP ID and title: WP-5.1 CIFAR-10 Frozen-Feature Controlled Ladder & Negative-Control Placebo
Status: DORMANT UNTIL GATE G3
Gate served: G4
Objective: Run our full audit protocol + Saunshi23-Debiased + RidgeDM-HeldOut on CIFAR-10 frozen embeddings across three models of increasing nonlinearity: (a) near-additive regularized linear/ridge classifier (negative control / placebo), (b) 2-layer ReLU MLP (moderate interactions), and (c) high-capacity / label-noise / few-shot-group MLP (strong interactions), at both group granularity (d=128) and individual-example granularity (d=50,000).
Why this changes a decision: Validates negative-control calibration on real image features and checks whether R_* cleanly tracks actual nonlinear-vs-linear datamodel gains on real ML tasks.
Inputs: data/processed/cifar10_feats.npz, configs/cifar_test_indices.json, src/estimators.py.
Preconditions: Gate G3 = GO and WP-5.0 passed.
Actions:
  1. Run exact negative-control placebo: deterministic ridge regression with fixed regularization on synthetic additive target + real CIFAR-10 features (must yield R_* consistent with 0, FPR ~ 5%).
  2. Run structured exchange-contrast audit (B in {256, 512, 1024}, p=0.5, s*=round(k/3), adaptive R*) on 200 frozen stratified test points (logging correct-class margin and log-loss simultaneously from the SAME model runs!).
  3. Run equal-budget Saunshi23-Debiased and RidgeDM-HeldOut baselines on the same 200 test points.
  4. Ground-truth external validation (on d=128 group task): fit an expensive oracle linear datamodel vs. nonlinear (quadratic/MLP/TNDM-style) datamodel on 2,000 held-out subsets to verify whether upfront R_hat_* predicts actual held-out R^2 gain of nonlinear over linear attribution.
Outputs and exact paths: results/cifar_probe_audit.parquet, results/cifar_validation_gain.parquet.
Verification: Zero missing runs; placebo passes; budget equality verified.
Scientific pass rule: Placebo FPR in [0.02, 0.08]; R_hat_* increases monotonically from linear probe to nonlinear MLP; Spearman correlation between upfront R_hat_* (at B=512) and actual nonlinear-over-linear datamodel held-out R^2 gain >= 0.50 across test points.
Scientific fail rule: Placebo fails (systematic false positive non-additivity on additive control) or R_hat_* fails to correlate with actual nonlinear datamodel gains (Spearman < 0.30).
Gate consequence: Required before spending GPU hours on full CNN/ResNet-9 (WP-5.2).
Dependencies: WP-4.3 (G3 GO), WP-5.0.
Can run in parallel with: None.
Compute, RAM, and expected runtime: 8 CPU cores or 1 GPU, < 8 GB RAM, 30–60 minutes.
Likely trap: Training separate models for each test point instead of evaluating ALL 200 test points on every trained model!
Recovery action: Evaluate all 200 test margins/losses in one forward pass per trained model, amortizing the B model trainings across all test points simultaneously (same as Ilyas et al. 2022 & Saunshi et al. 2023).
```

```text
WP ID and title: WP-5.2 CIFAR-10 End-to-End Neural Network (Small CNN / ResNet-9 FFCV) Audit
Status: DORMANT UNTIL GATE G3
Gate served: G4
Objective: Execute the three-way variance decomposition (W_1, R_*, sigma^2) and additive ceiling R^2_add audit on end-to-end CIFAR-10 CNN / ResNet-9 training (d = 50,000 individual examples, k = 25,000, s* = 8,333) at B = 512–1,024 models, comparing against equal-budget Saunshi23-Debiased and published MadryLab/Saunshi CIFAR-10 margin-vs-linearity patterns.
Why this changes a decision: Tests whether the method survives genuine deep-learning SGD stochasticity and delivers a novel empirical discovery beyond Saunshi et al. (2023) and Ilyas et al. (2022).
Inputs: CIFAR-10 raw dataset, configs/cifar_test_indices.json, src/estimators.py.
Preconditions: WP-5.1 passed.
Actions:
  1. Run pilot (B = 64, M = 4, R = 4) to measure empirical SGD noise sigma^2 vs. contrast energy across the 200 test points and choose optimal R* (target M >= 20–32, R in {4, 6}, B in {512, 1024}).
  2. Execute checkpointed quartet training (shardable across local GPU or Colab fleet; include safe `google.colab.files.download` fallback in any Colab notebook) logging all 10,000 CIFAR-10 test margins per model!
  3. Run sensitivity analysis: (a) unconditional random init vs. fixed init theta_0, (b) p = 0.5 vs. p = 0.25 slice fraction, and (c) correct-class margin vs. cross-entropy loss vs. probability output scale.
  4. Compare equal-budget (B = 512) precision and negative-estimate rate against Saunshi23-Debiased, and cross-check margin-stratified R^2_add against published MadryLab / Saunshi CIFAR-10 patterns.
Outputs and exact paths: results/cifar_cnn_audit.parquet, results/cifar_cnn_sensitivity.parquet.
Verification: All quartet shards checksummed and merged; zero missing seeds; model test accuracy within expected 50%-subset range (~82%–90% for ResNet-9).
Scientific pass rule: Replicates margin-vs-linearity trend (low-margin boundary examples have lower R^2_add); cleanly separates SGD noise sigma^2 from true non-additivity R_* with median CI width <= 0.15 on R^2_add across non-degenerate test points; significantly outperforms equal-budget Saunshi23 in stability/negative-estimate rate and precision.
Scientific fail rule: SGD noise sigma^2 completely buries R_* across all test points and margin strata even at B = 1,024, or findings contradict trusted MadryLab/Saunshi baselines without explainable mechanism.
Gate consequence: Core input to Gate G4.
Dependencies: WP-5.1.
Can run in parallel with: None.
Compute, RAM, and expected runtime: 1 GPU (or sharded Colab GPUs), 16 GB RAM, 3–8 GPU-hours (checkpointed every 4 quartets).
Likely trap: Data-augmentation randomness or batch-norm running stats leaking across subsets or differing subtly between quartets.
Recovery action: Strictly isolate each model training in a fresh deterministic-seed subprocess keyed by `(quartet_id, subset_role, rep_id)`.
```

```text
WP ID and title: WP-5.3 Applied-Study Gate G4 Memo
Status: DORMANT UNTIL GATE G3
Gate served: G4
Objective: Synthesize CIFAR-10 probe, CNN/ResNet-9, placebo, sensitivity, and MadryLab-reference findings into `reports/g4_app_memo.md` and issue the Gate G4 verdict.
Why this changes a decision: Determines whether the empirical contribution justifies moving to Phase 6/7 (theory and paper consolidation) or requires pivoting/killing.
Inputs: results/cifar_probe_audit.parquet, results/cifar_validation_gain.parquet, results/cifar_cnn_audit.parquet, results/cifar_cnn_sensitivity.parquet.
Preconditions: WP-5.1 and WP-5.2 complete.
Actions:
  1. Generate applied figures: three-way variance decomposition bar/ternary plot across margin deciles, upfront R_hat_* vs. realized nonlinear datamodel gain scatter plot, equal-budget comparison vs. Saunshi23 on CIFAR-10, and fixed-init vs. random-init sensitivity plot.
  2. Write `reports/g4_app_memo.md` addressing all 6 required items of `plan-contract.md` §5.3 and issuing one explicit Gate G4 decision.
Outputs and exact paths: reports/g4_app_memo.md, figures/fig_app_decomp.png, figures/fig_app_gain.png, figures/fig_app_saunshi.png.
Verification: Figures regenerate reproducibly via `python scripts/make_app_figures.py`.
Scientific pass rule: Gate G4 GO (or meaningful PIVOT) conditions met.
Scientific fail rule: Gate G4 INCREMENTAL-ONLY or KILL conditions triggered.
Gate consequence: Unlocks Phase 6 (Impact reassessment) only on GO or approved PIVOT.
Dependencies: WP-5.1, WP-5.2.
Can run in parallel with: None.
Compute, RAM, and expected runtime: 2 CPU cores, < 4 GB RAM, < 5 minutes.
Likely trap: Calling a discrepancy with Ilyas et al. (2022) a "discovery" before checking whether subset-size distribution, output scaling (margin vs. loss), or SGD noise explains it.
Recovery action: Investigate every discrepancy against output-scale and init-conditioning sensitivity runs before interpreting.
```

---

### Phase 6: Reassess Impact Before Theory
- **Status:** **`DORMANT UNTIL GATE G4`**
- **Purpose and scientific question:** Re-score all 8 impact dimensions using real G3 and G4 evidence and decide via Gate G5 whether formal theory investment (`GO-THEORY`) is genuinely load-bearing or whether empirical evidence already suffices (`GO-WRITE`), needs a pivot (`PIVOT`), or falls below bar (`INCREMENTAL-ONLY` / `KILL`).
- **Prerequisites:** Gate G4 = `GO` (or approved `PIVOT`).
- **Deliverables:** `reports/g5_theory_gate.md`.
- **Compute and data needs:** CPU only, $< 1$ hour.

```text
WP ID and title: WP-6.1 Post-Empirical Impact Audit and Gate G5 Decision
Status: DORMANT UNTIL GATE G4
Gate served: G5
Objective: Update the 8-dimension impact table using actual G3/G4 evidence, draft the final one-sentence contribution and "Why not use Saunshi23 / OLS-LOF?" answer, and select exactly one Gate G5 decision (GO-THEORY / GO-WRITE / PIVOT / INCREMENTAL-ONLY / KILL).
Why this changes a decision: Prevents wasting weeks proving decorative theorems or polishing an empirically dead story.
Inputs: reports/g3_sim_memo.md, reports/g4_app_memo.md, Section 10 deferred theory table.
Preconditions: Gate G4 cleared.
Actions:
  1. Re-score every row of Section 5.1 using realized numbers (replacing all UNTESTED cells).
  2. Audit each deferred theory target in Section 10: keep ONLY targets that directly secure a surviving claim, validate reported CIs, or sharpen the separation against Saunshi et al. (2023).
  3. Record explicit Gate G5 decision in `reports/g5_theory_gate.md`.
Outputs and exact paths: reports/g5_theory_gate.md.
Verification: Every retained theorem maps to a surviving empirical claim and a verified primary source.
Scientific pass rule: Clear GO-THEORY or GO-WRITE verdict with all core impact scores >= 2.
Scientific fail rule: Contribution still rests on promised theory rather than demonstrated G3/G4 value.
Gate consequence: Unlocks Phase 7 (only if GO-THEORY) or jumps directly to Phase 8 (if GO-WRITE); stops if INCREMENTAL-ONLY/KILL.
Dependencies: WP-5.3.
Can run in parallel with: None.
Compute, RAM, and expected runtime: Minimal (analysis/writing).
Likely trap: Reflexively selecting GO-THEORY to add theorem bulk when GO-WRITE + 2 crisp enabling propositions is stronger.
Recovery action: Apply strict decision-value filter: every theorem must answer a concrete referee objection from Section 5.
```

---

### Phase 7: Evidence-Earned Theory
- **Status:** **`DORMANT UNTIL GATE G5`** (executes only if G5 = `GO-THEORY`).
- **Purpose and scientific question:** Prove the narrow, high-leverage theoretical results listed in Section 10 that secure our finite-sample sandwich bounds, optimal exchange scale $s^*$, non-asymptotic concentration / CLT inference, and formal sample-complexity separation against 2-point noise-stability estimators (Saunshi et al., 2023).
- **Prerequisites:** Gate G5 = `GO-THEORY`.
- **Deliverables:** `theory/proofs_main.tex`, `tests/test_theory_falsifiers.py`, `reports/theory_audit.md`.
- **Compute and data needs:** CPU only for numerical falsification checks ($< 30$ min).

```text
WP ID and title: WP-7.1 Minimax Spectral Sandwich & Optimal Exchange Scale Theorem (T1–T2)
Status: DORMANT UNTIL GATE G5
Gate served: G6
Objective: Prove Theorem T1 (exact Johnson-scheme spectral identity + uniform finite-d sandwich bounds at s*) and Proposition T2 (exact odd-degree annihilation of complementary halves and O(1/d^2) collapse of single swaps), verified by numerical boundary falsifiers.
Why this changes a decision: Formally secures the quantitative +/-5.9% sandwich guarantee and explains the empirical dominance of s* over s=k/4, s=1, and s=k/2.
Inputs: docs/enabling_spec.md, src/spectral.py, Filmus (2016) `arXiv:1406.0142`.
Preconditions: Gate G5 = GO-THEORY.
Actions:
  1. Write full step-by-step proofs in `theory/proofs_spectral.tex` mapping directly to Eberlein polynomial identities on J(d, k).
  2. Write `tests/test_theory_falsifiers.py` stress-testing every inequality across boundary cases (d=8..10,000, odd/even k, small p, extremal degrees l=2, 3, k).
Outputs and exact paths: theory/proofs_spectral.tex, tests/test_theory_falsifiers.py.
Verification: `pytest -q tests/test_theory_falsifiers.py` passes with zero counterexamples; independent proof-trace check passes.
Scientific pass rule: Exact inequalities hold uniformly for all valid (d, k, s) in stated regime with sharp constants.
Scientific fail rule: Counterexample found in boundary sweep (tighten hypotheses or downgrade constant honestly).
Gate consequence: Feeds into Phase 8 paper draft.
Dependencies: WP-6.1.
Can run in parallel with: WP-7.2.
Compute, RAM, and expected runtime: 2 CPU cores, < 1 GB RAM, < 15 minutes (numerical checks).
Likely trap: Confusing asymptotic limit (d -> inf) bounds with exact finite-d inequalities for small d (e.g., d=32 has ratio 1.247 vs. asymptotic 1.125).
Recovery action: State both exact finite-(d, k) constants and explicit O(1/d) asymptotic convergence bounds.
```

```text
WP ID and title: WP-7.2 Finite-Sample U-Statistic Inference, Optimal R*, and Separation vs. 2-Point Noise Stability (T3–T4)
Status: DORMANT UNTIL GATE G5
Gate served: G6
Objective: Prove Theorem T3 (exact variance, non-asymptotic concentration / Berry-Esseen / CLT validity of the replicated exchange-contrast U-statistic and optimal replicate count R*) and Proposition T4 (variance/sample-complexity separation showing O(1/eps^2) invariant to ||b|| vs. Vandermonde 2-point noise stability variance scaling with (B_0 + B_1)^2 / rho^2).
Why this changes a decision: Directly answers the hardest referee objection comparing against Saunshi et al. (ICLR 2023) and validates all reported confidence intervals.
Inputs: docs/enabling_spec.md, Saunshi et al. (2023) `arXiv:2210.01072` Thm 4.2, classical U-statistic theory (Hoeffding 1948 / Serfling 1980).
Preconditions: Gate G5 = GO-THEORY.
Actions:
  1. Derive exact variance, sub-exponential / Bernstein concentration (under bounded/sub-Gaussian Y), and asymptotic normality of the three-way decomposition and delta-method/Fieller CI for R^2_add.
  2. Construct explicit witness family (pure additive f with large ||b|| + small degree-2 perturbation R_* = eps) proving variance separation against 2-point Vandermonde estimators.
  3. Numerically verify theoretical variance and concentration curves against simulation outputs in `tests/test_theory_falsifiers.py`.
Outputs and exact paths: theory/proofs_inference.tex, reports/theory_audit.md.
Verification: Empirical variance across 1,000 MC runs matches Theorem T3 formula within 5%.
Scientific pass rule: Exact variance and separation witnesses verified analytically and numerically with zero gaps.
Scientific fail rule: Separation relies on contrived assumption violated by fair tuned baselines (downgrade to empirical observation + exact variance comparison).
Gate consequence: Feeds into Phase 8 paper draft.
Dependencies: WP-6.1.
Can run in parallel with: WP-7.1.
Compute, RAM, and expected runtime: 2 CPU cores, < 1 GB RAM, < 15 minutes (numerical checks).
Likely trap: Claiming an information-theoretic lower bound against *all* 2-point algorithms when the proof only covers Vandermonde polynomial inversion of h(rho).
Recovery action: State Proposition T4 precisely for linear/polynomial combinations of 2-point noise-stability estimators h(rho_1), ..., h(rho_m) unless a general minimax 2-query lower bound is cleanly proved.
```

---

### Phase 8: Paper and Venue Stress Test
- **Status:** **`DORMANT UNTIL GATE G5`**
- **Purpose and scientific question:** Assemble the smallest, tightest paper around the surviving contribution, run an independent skeptical-referee stress test, verify full clean-room reproducibility, and issue the final Gate G6 classification.
- **Prerequisites:** Gate G5 = `GO-WRITE` or Phase 7 complete.
- **Deliverables:** `paper/main.tex`, `paper/refs.bib`, `reports/g6_submission_memo.md`, `scripts/reproduce_all.sh`.

```text
WP ID and title: WP-8.1 Minimal Coherent Manuscript, Clean-Room Reproducibility, and Gate G6 Audit
Status: DORMANT UNTIL GATE G5
Gate served: G6
Objective: Draft the concise manuscript (strictly adhering to clean prose without decorative modules), verify clean-room regeneration of every table/figure from saved artifacts, conduct an adversarial 3-reviewer simulation, and record Gate G6 venue-fit assessment (NeurIPS / ICML / JMLR).
Why this changes a decision: Prevents submitting an under-verified, bloated, or poorly positioned draft.
Inputs: All cleared gate memos (G2–G5), figures, tables, theory proofs (if G5 = GO-THEORY).
Preconditions: G5 cleared (and WP-7.1/7.2 complete if GO-THEORY).
Actions:
  1. Draft `paper/main.tex` and verified DOI/URL `paper/refs.bib` centered strictly on the surviving contribution.
  2. Run `scripts/reproduce_all.sh` in a clean environment to verify every number, table, and figure matches the manuscript.
  3. Write `reports/g6_submission_memo.md` with skeptical-referee simulation, checklist against all 10 high-risk reasoning failures (`gate-rubric.md` §7), and reasoned venue-fit comparison (never predicting acceptance).
Outputs and exact paths: paper/main.tex, paper/refs.bib, scripts/reproduce_all.sh, reports/g6_submission_memo.md.
Verification: LaTeX compiles cleanly with zero undefined references; `reproduce_all.sh` exits 0; every citation carries a verified DOI/arXiv URL.
Scientific pass rule: Gate G6 verdict = `strong field-paper candidate` with all core scores >= 2 and zero open blockers.
Scientific fail rule: Unanswered referee blocker or irreproducible artifact.
Gate consequence: Final submission readiness decision.
Dependencies: WP-6.1 (and WP-7.1, WP-7.2 if GO-THEORY).
Can run in parallel with: None.
Compute, RAM, and expected runtime: 4 CPU cores, < 4 GB RAM, < 30 minutes (for verification script).
Likely trap: Stuffing decorative extensions (multi-scale Vandermonde, excessive theorem lists) into the main text.
Recovery action: Keep the main paper focused on the minimax single-scale quartet + R* + three-way decomposition + CIFAR-10 diagnostic story; relegate 2^3 Walsh Cube to a crisp 1-paragraph ablation/appendix.
```

---

## 8. Simulation Study Specification (`DORMANT UNTIL GATE G2`)

### 8.1 Claims-to-Experiments Matrix

| Claim | Mechanism | DGP | Primary metric | Baseline | Ablation | Pass threshold | Falsifier | Output |
|---|---|---|---|---|---|---|---|---|
| C1: Exact degree-0/1 cancellation & budget advantage | Annihilation of $B_0, B_1$ in $D$ | DGP-4, DGP-5 (diffuse deg-2, sparse deg-2, deg-3, threshold) | Budget $B_{80}$ for 80% power at $\alpha=0.05$ ($R_*/\operatorname{Var}(f)=0.10$) | Saunshi23-Debiased (std & tuned $\rho$), RidgeDM-HeldOut, OLS-LOF | SingleSwap ($s=1$), CompHalf ($s=k/2$) | $B_{80}(\text{Opt}) \le 0.5 \cdot B_{80}(\text{best fair dim-free baseline})$ across $\ge 2$ families | $B_{80}(\text{Opt}) > 0.5 \cdot B_{80}(\text{Saunshi23})$ | `results/sim_main.parquet` |
| C2: Tight quantitative $R_*$ & $R_{\mathrm{add}}^2$ recovery | Minimax Eberlein ratio $\lambda_{\max}/\lambda_{\min} \le 1.125$ at $s^*$ | DGP-1, DGP-2, DGP-5, DGP-9 | Relative bias & RMSE of $\hat{R}_*$ and $\hat{R}_{\mathrm{add}}^2$ | Saunshi23-Debiased, OLS-LOF | SeedContrast ($s=k/4$) | $|\text{RelBias}(\hat{R}_*)| \le 10\%$ across deg-2, deg-3, deg-4+; lower RMSE than Saunshi23 | $|\text{RelBias}| > 12\%$ or RMSE worse than Saunshi23 | `results/sim_main.parquet` |
| C3: Valid finite-sample null calibration | Exact replicate cross-product debiasing | DGP-3 (pure additive, dense & sparse $b$, huge $\|b\|$), DGP-7 (heteroscedastic & $t_4$) | Empirical Type-I error at $\alpha=0.05$ & 95% CI coverage | RidgeDM-HeldOut, Saunshi23-Debiased | Unreplicated $D^2$ (no debiasing) | FPR $\in [0.03, 0.07]$; CI coverage $\in [0.92, 0.97]$ | FPR $> 0.08$ or coverage $< 0.88$ | `results/sim_main.parquet`, `results/sim_crossover.parquet` |
| C4: Optimal replicate allocation $R^*$ improves noisy SNR | Tradeoff $R\operatorname{Var}(D_0^2)$ vs. $32\sigma^4/(R-1)$ | DGP-2, DGP-5 across $\sigma^2 \in \{0.05, 0.25, 0.50\}$ | Power & variance of $\hat{R}_*$ at fixed $B$ | Fixed $R=2$ | Adaptive $R^*$ vs. fixed $R \in \{2, 4, 6\}$ | Adaptive $R^*$ reduces $B_{80}$ by $\ge 25\%$ at $\sigma^2 \ge 0.25$ with no loss at $\sigma^2 = 0.05$ | Adaptive $R^*$ hurts power vs. $R=2$ | `results/sim_ablations.parquet` |
| C5: Honest crossover vs. regression incumbents | $O(1)$ vs. $O(d)$ or $O(s_0 \log d)$ scaling | DGP-6 (grid over $d$ and sparsity $s_0$) | Power & RMSE across $(d, s_0, B)$ | OLS-LOF, Sparse-Lasso Held-Out | None | Exact empirical crossover matches theoretical $B \approx 2d$ boundary | OLS-LOF or Lasso dominates even at $d \ge 512, B \le 512$ | `results/sim_crossover.parquet` |
| C6: Dimension-free scaling | Eberlein convergence as $d \to \infty$ | DGP-10 ($d \in \{128, 1024, 10^4, 5\cdot 10^4\}$) | Power, RMSE, wall time, RAM | SingleSwap ($s=1$) | $2^3$ Walsh Cube | Power at $d=50{,}000$ within $\pm 5\%$ of $d=128$ at identical $B$ | Power degrades with $d$ | `results/sim_crossover.parquet` |

### 8.2 Ten-Step DGP Ladder
1. **DGP-1 (Noiseless known-truth recovery):** $\sigma^2 = 0$, exact degree-2, degree-3, and mixed degree-2+3+4 functions on $J(d, k)$ verifying $\pm 5.9\%$ spectral sandwich accuracy.
2. **DGP-2 (Correctly specified stochastic case):** $\sigma^2 \in \{0.05, 0.25, 0.50\}$ homoscedastic Gaussian retraining noise, $\operatorname{Var}(f)=1$, $R_* \in \{0.05, 0.10, 0.25\}$.
3. **DGP-3 (Null / no-advantage case):** Purely additive $f(S) = a + \sum_{j \in S} b_j$ ($R_* = 0$) with strong mean $a = 2.0$ and dense or sparse $b$ ($\operatorname{Var}(f) = 1.0, 5.0$), verifying exact $B_0/B_1$ invariance and Type-I error control.
4. **DGP-4 (Baseline-favorable case):** (a) Small $d = 32$ with $B = 256 \gg 2d$ (favorable to exact OLS-LOF), and (b) $d = 256$ with 5-sparse additive $b$ and low noise (favorable to Sparse-Lasso).
5. **DGP-5 (Proposed-mechanism-favorable case):** $d \in \{128, 1024\}$, $B \in \{128, 256, 512\}$, $R_*/\operatorname{Var}(f) = 0.10$ across three distinct families: (a) diffuse dense degree-2, (b) sparse 10-pair degree-2, and (c) pure degree-3 triple interactions.
6. **DGP-6 (Crossover grid):** $d \in \{16, 32, 64, 128, 256, 1024\} \times B \in \{128, 256, 512, 1024\}$ mapping exact win/loss regions against OLS-LOF and Sparse-Lasso.
7. **DGP-7 (Misspecification & noise pathologies):** Heteroscedastic retraining noise $\sigma^2(S) \in [0.1, 0.4]$ correlated with $f(S)$, plus heavy-tailed Student-$t_4$ noise.
8. **DGP-8 (Realistic measurement & interaction skewness):** Extreme sparse single-pair interaction (heavy kurtosis in $D_0^2$) and near-constant test point ($\operatorname{Var}(f) = 0.02 \ll \sigma^2$) testing screening and bootstrap CIs.
9. **DGP-9 (Application-like nonlinearities):** Non-polynomial redundancy/complementarity functions (threshold/AND-OR groups and small synthetic neural-network margin proxy mimicking CIFAR-10 boundary points).
10. **DGP-10 (Computational & dimensional scaling):** $d \in \{128, 1024, 10000, 50000\}$ at fixed $B = 512$, measuring statistical power invariance, wall-clock overhead, and peak memory.

### 8.3 Fair Comparison Protocol
- **Equal retraining budget $B$:** Every method calls the noisy oracle `Y = eval_model(S, seed)` at most $B$ times total (enforced by a hard call counter, including any pilot or CV runs).
- **Fair baseline tuning:** Saunshi23-Debiased receives **major upgrades over raw published code**: global mean centering (removing $B_0$ variance), exact replicate debiasing at $\rho = 1$, and evaluation under both their default small-$\rho$ grid and a wider slice-adapted $\rho$ grid $[0, 0.25, 0.5, 1.0]$. Ridge/Lasso datamodels use internal LOOCV/GCV within their training split at zero extra oracle calls.
- **Metrics hierarchy:** Primary metrics: (1) statistical power at $\alpha = 0.05$ / budget $B_{80}$ for 80% power, and (2) RMSE and relative bias of $\hat{R}_*$. Secondary metrics: empirical Type-I error, 95% CI coverage for $R_*$ and $R_{\mathrm{add}}^2$, negative-estimate rate, and runtime/RAM.
- **Power-calibrated replication count:** Determine $N_{\text{MC}}$ in WP-3.2 (target $N_{\text{MC}} = 400$, guaranteeing binomial power SE $\le 0.025$ worst-case and $\le 0.020$ at 80% power). All runs seeded deterministically via `SeedSequence(master_seed, dgp_id, rep_id)`.

### 8.4 Simulation Gate Memo Template (`reports/g3_sim_memo.md`)
Must contain: (1) preregistered expectations from `configs/sim_prereg.yaml`, (2) full result tables and plots with 95% MC CIs, (3) any protocol deviations logged explicitly, (4) strongest baseline's best case, (5) proposed method's honest failure region (e.g., small $d \ll B/2$, extreme 1-pair sparsity at tiny $M$), (6) ablation evidence isolating $s^*$ and $R^*$, (7) practical effect sizes ($B_{80}$ savings ratio and CI widths), and (8) one explicit Gate G3 verdict.

---

## 9. Applied Study Specification (`DORMANT UNTIL GATE G3`)

### 9.1 Early Read-Only Feasibility Audit (WP-5.0)
Permitted before Gate G3 strictly as read-only verification of CIFAR-10 download, frozen ResNet-18/CLIP embedding extraction, single-model timing on available hardware, and documentation of `MadryLab/datamodels-data` access constraints. Zero outcome inspection or hyperparameter tuning allowed.

### 9.2 Fourteen-Point CIFAR-10 Application Protocol
1. **Substantive question and target population:** On real image classification (CIFAR-10), how much of model prediction variance across random 50%-size training subsets is fundamentally non-additive ($R_*$), how much is explainable by additive TDA ($W_1$), and how much is irreducible SGD noise ($\sigma^2$)? Does our cheap upfront audit predict which test examples actually benefit from nonlinear over linear datamodels?
2. **Unit, treatment, timing, outcome, covariates, estimand:** Unit: training examples ($d = 50{,}000$) or semantic/random training shards ($d = 128$ groups). Treatment: inclusion in fixed-size training subset $S \in \binom{[d]}{k}$ ($k = d/2$, sensitivity $k = d/4$). Outcome: correct-class logit margin $f(S; x_{\text{test}}) = z_{y^*}(x_{\text{test}}) - \max_{c \neq y^*} z_c(x_{\text{test}})$ (matching Ilyas et al., 2022 and Saunshi et al., 2023), plus cross-entropy loss sensitivity. Estimands: $R_*(x_{\text{test}})$, $\operatorname{Var}(f(S; x_{\text{test}}))$, $\sigma^2(x_{\text{test}})$, and $R_{\mathrm{add}}^2(x_{\text{test}})$ across 200 stratified test examples.
3. **Identification assumptions & design:** Randomized subset assignment via exact uniform slice exchange quartets eliminates confounding by construction; independent training seeds/shuffles/inits ensure conditional noise independence across replicates.
4. **Inclusion/exclusion rules:** Stratify 200 test points evenly across 10 baseline-margin deciles from a single independent reference model (frozen before any audit run). Apply predeclared screening rule ($\widehat{\operatorname{Var}}(f)/\mathrm{SE} > 2.0$) when reporting ratio $R_{\mathrm{add}}^2$ (never dropping points when reporting unnormalized $R_*$).
5. **Power/precision assessment:** Pilot 4 quartets ($B=64$) in WP-5.2 to estimate empirical $\sigma^2/\operatorname{Var}(f)$ and select $R^*$ and total budget $B \in \{512, 1{,}024\}$ targeting median CI half-width $\le 0.075$ on $R_{\mathrm{add}}^2$.
6. **Frozen preprocessing:** Standard CIFAR-10 normalization and fixed FFCV/PyTorch training schedule frozen before comparative runs.
7. **Known result to reproduce:** Reproduce the established Ilyas et al. (2022) / Saunshi et al. (2023) empirical relationship that confident high-margin test examples exhibit high linear-datamodel fidelity while decision-boundary (small-margin) test examples exhibit markedly lower linearity.
8. **Strongest incumbent analysis:** Equal-budget ($B = 512$) slice-adapted, mean-centered, replicate-debiased **Saunshi et al. (2023)** estimator and **CV-Ridge linear datamodel held-out residual**, plus external cross-check against published MadryLab Datamodels metrics.
9. **Negative controls and placebos:** (a) Synthetic additive target on real CIFAR-10 frozen features (exact $R_* = 0$), and (b) heavily regularized ridge linear probe on frozen features (near-additive regime), verifying near-zero false detections.
10. **Sensitivity analyses:** (a) Unconditional random initialization vs. fixed initialization $\theta_0$ (separating optimization-basin non-additivity from fixed-basin non-additivity), (b) slice fraction $p = 0.5$ vs. $p = 0.25$, (c) margin vs. cross-entropy loss vs. probability output scale, and (d) example granularity ($d = 50{,}000$) vs. group granularity ($d = 128$).
11. **One primary novel empirical finding:** Quantitative three-way separation of CIFAR-10 prediction variance across difficulty deciles showing what fraction of "linear datamodel failure" on boundary test points is **true non-additive data interaction $R_*$** versus **irreducible SGD variance $\sigma^2$**, validated by showing upfront $\hat{R}_*$ (at $B = 512$) strongly predicts realized held-out $R^2$ improvement of nonlinear (quadratic/MLP/TNDM) over linear datamodels.
12. **Heterogeneity / subgroup policy:** Predeclared stratification by baseline margin decile and class-confusion ambiguity (top-2 margin gap) only; no post-hoc cherry-picking of individual images without multiple-testing correction (Benjamini-Hochberg FDR at $q = 0.10$).
13. **Robustness to measurement/composition:** Check sensitivity to swapping feature backbone (ResNet-18 vs. CLIP) on probes and varying batch size / epochs on CNNs.
14. **Interpretation boundaries:** Results quantify non-additivity *for the specified learning algorithm, slice size $k$, granularity $d$, and output metric*; they do not claim universal non-additivity across all architectures or dataset scales.

### 9.3 Application Gate Memo Criteria (`reports/g4_app_memo.md`)
Requires verified evidence that: (1) pipeline reproduces the trusted margin-vs-linearity pattern, (2) negative-control placebo passes calibration, (3) primary three-way decomposition and gain-prediction finding survive predeclared sensitivity checks (init conditioning, output scale, $p$), (4) method outperforms equal-budget Saunshi23 and provides actionable guidance unavailable to incumbents, (5) uncertainty is honest (including screened near-constant test points), and (6) every anomaly was investigated before claiming discovery.

---

## 10. Deferred Theory Program (`DORMANT UNTIL GATE G5`)

Substantial theorem-proving is strictly deferred until Gates G3, G4, and G5 (`GO-THEORY`) clear. Only four compact, high-decision-value targets are retained (cut any target that G3/G4 renders unnecessary):

| Target | Why evidence says it matters | Exact statement sketch | Tag | Source result | Adaptation gap | Numerical falsifier | Stop rule |
|---|---|---|---|---|---|---|---|
| **T1: Exact Johnson-Scheme Spectral Sandwich & Minimax Scale $s^*$** | Secures $\pm 5.9\%$ quantitative estimation of $R_*$ across *all* nonlinear degrees $\ell \ge 2$ without degree truncation | For any $f \in L^2(\binom{[d]}{k})$, $\lambda_{\min}(d,k,s) R_* \le \mathbb{E}[D^2] \le \lambda_{\max}(d,k,s) R_*$ with exact $\lambda_\ell = 4 - 8\mu_\ell(s) + 4\mu_\ell(2s)$; at $s^* = \min(\lfloor k/2\rfloor, \operatorname{round}(\frac{2}{3}k(1-p)))$, $\lambda_{\max}/\lambda_{\min} \to 9/8 = 1.125$ for $p \in [1/4, 1/2]$ and $\le 2$ for all $p \in (0, 1/2]$. | `adaptation` | Filmus (2016, `arXiv:1406.0142`), Johnson scheme Eberlein eigenvalues | Derive exact finite-$d$ uniform lower/upper bounds over $\ell \in \{2, \dots, k\}$ and closed-form minimax $s^*(p)$ | Grid check over all $d \in [16, 10^4], p \in [0.05, 0.5], \ell \in [2, k]$ | Stop if finite-$d$ bound requires messy casework; prove sharp asymptotic + exact finite-$d$ computable sandwich |
| **T2: Blind-Spot & Single-Swap Collapse Characterization** | Explains why naive designs ($s=1$, $s=k/2$) fail catastrophically | At $p=1/2$: (a) $s=1 \implies \lambda_2 = \frac{128(d-1)}{d^2(d-2)} = \Theta(d^{-2})$; (b) $s=k/2 \implies \lambda_{2m+1} \equiv 0$ for all odd degrees $\ge 3$. | `direct` | Filmus (2016); Eberlein symmetry $\mu_\ell(d, d/2, d/2) = (-1)^\ell$ | Short algebraic verification | Brute-force check on $d=12, 32, 128$ | Trivial (< 1 page); keep as enabling proposition |
| **T3: Non-Asymptotic Concentration, CLT, & Optimal Replicate Allocation $R^*$** | Validates all reported CIs, null tests, and the $R^* \approx 1 + \sqrt{32\sigma^4/\operatorname{Var}(D_0^2)}$ budget rule | Under sub-Gaussian/bounded $Y(S)$ with independent replicates, exact variance $\operatorname{Var}(\bar{Q}) = \frac{4}{B}[R\operatorname{Var}(D_0^2) + 16\sigma^2\mathbb{E}[D_0^2] + \frac{32\sigma^4}{R-1}]$, Bernstein tail bound $O(\varepsilon^{-2})$ independent of $d, a, \|b\|$, and joint CLT for $(\hat{R}_*, \widehat{\operatorname{Var}}(f), \hat{\sigma}^2)$. | `adaptation` | Hoeffding (1948) U-statistics; Serfling (1980) Ch. 5; Owen (2013) variance components | Couple within-quartet U-statistic with across-quartet independence and Fieller/delta ratio inference | 1,000-rep empirical variance & coverage verification across $\sigma^2, R$ | Stop at exact variance + CLT + sub-Gaussian Bernstein bound; skip heavy minimax optimality |
| **T4: Variance / Rate Separation vs. 2-Point Noise-Stability Estimators** | Directly answers the #1 referee objection against Saunshi et al. (ICLR 2023) | On the slice/hypercube family $f(S) = a + \sum_{j \in S} b_j + \sqrt{\varepsilon} g_2(S)$ with $\|b\|_2$ large, our contrast achieves $O((\sigma^4 + \varepsilon^2)/\varepsilon^2)$ testing complexity independent of $(a, \|b\|)$, whereas Vandermonde 2-point noise stability (Saunshi et al. Thm 4.2) has variance $\Omega((B_0 + B_1 + \sigma^2)^2 / \rho^2)$ and requires $\Omega(\varepsilon^{-3})$ evaluations under degree-2 truncation. | `adaptation` | Saunshi et al. (2023, `arXiv:2210.01072`), Thm 4.2 & proof in `appendix_proofs.tex` | Formalize exact variance lower bound for polynomial Vandermonde combinations of $\hat{h}(\rho_i)$ | Numerical check of variance ratio vs. $\|b\|_2^2 \in [1, 100]$ | Keep strictly scoped to polynomial/Vandermonde 2-point noise-stability estimators unless general 2-query lower bound is clean |

---

## 11. Risk Register

| Risk | Probability | Damage | Earliest detector | Prevention | Recovery | Terminal? | Owner package |
|---|---|---|---|---|---|---|---|
| Prior-art collision with Saunshi et al. (ICLR 2023) | High (already detected) | Fatal if ignored | Phase-1 E3 audit (done) | Make replicate-debiased slice-adapted Saunshi23 our #1 baseline in G3 & G4; prove separation T4 | If tuned Saunshi23 closes gap to $< 1.5\times$, classify `INCREMENTAL-ONLY` and stop | Yes (if gap vanishes) | WP-4.1, WP-5.1, WP-7.2 |
| Weak-baseline illusion (unfair ridge/Saunshi comparison) | Medium | High | WP-2.3 preregistration & WP-4.1 | Upgrade Saunshi23 (centering + replicate debiasing + tuned $\rho$) and include exact OLS-LOF for small $d$ | Report honest crossover map showing exactly where OLS-LOF/Lasso wins | No (healthy scope) | WP-2.2, WP-4.2 |
| High SGD noise $\sigma^2$ swamping $R_*$ on CIFAR-10 ResNet-9 | Medium-High | High | WP-5.2 pilot ($B=64$) | Optimal $s^*$ + optimal $R^* \in \{4, 6\}$ + amortize models across 200 stratified test points + margin-decile pooling | Pivot primary ResNet-9 estimand to margin-decile aggregate $R_*$ and fixed-init $R_*(\theta_0)$ while keeping per-point audit on MLP probes | Potentially (if even aggregates fail) | WP-5.2 |
| Ratio $R_{\mathrm{add}}^2$ instability near $\operatorname{Var}(f) \approx 0$ | High | Medium | WP-2.2 unit tests | Keep unnormalized $R_*$ primary; screen $\widehat{\operatorname{Var}}(f)/\mathrm{SE} > 2.0$ for $R_{\mathrm{add}}^2$; use quartet bootstrap / Fieller CIs | Report $R_{\mathrm{add}}^2$ strictly on screened non-degenerate test points with explicit screening count | No | WP-2.2, WP-5.2 |
| Sparse heavy-tailed interactions breaking normal CLT at small $M$ | Medium | Medium | WP-4.2 stress test (DGP-8) | Enforce hard quartet floor $M \ge 16$ inside $R^*$ rule; test Studentized quartet bootstrap | Recommend $M \ge 24$ default and report sparse-interaction coverage boundary honestly | No | WP-2.2, WP-4.2 |
| Granularity conflation ($d$ groups vs. $N$ examples) | Medium | Medium | WP-2.2 spec review | Explicit notation $R_*^{(d)}$; run CIFAR-10 at both $d=128$ groups (for oracle validation) and $d=50{,}000$ examples | Never extrapolate group $R_*$ as example $R_*$ | No | WP-2.2, WP-5.1 |
| MadryLab `datamodels-data` S3 requester-pays / missing replicates | High (verified) | Low | Phase-0/WP-5.0 audit | Use MadryLab solely as external published reference; run our own structured quartets on CIFAR-10 | Zero dependency on requester-pays S3 downloads | No | WP-5.0 |
| Computational infeasibility of full CNN sweeps | Medium | Medium | WP-5.0 single-run timing | Run fast frozen-feature probes first (WP-5.1); shard ResNet-9 quartets across GPUs or Colab with checkpointing | Use fast ResNet-9 FFCV (~15–30s/run) or compact CNN if GPU is limited | No | WP-5.0, WP-5.2 |
| Decorative theory bloat | Medium | Medium | Gate G5 review | Dormant theory until G5 = `GO-THEORY`; retain max 4 high-leverage targets | Choose `GO-WRITE` if empirical evidence already carries the paper | No | WP-6.1 |

---

## 12. Reproducibility and Artifact Map

### 12.1 Self-Contained VM Repository Layout (All Paths Relative to `./`)
```text
./
├── research_idea.md
├── research_plan.md
├── environment.yml              # Locked Python 3.10+, numpy, scipy, torch, torchvision, scikit-learn, pyarrow, pytest
├── configs/
│   ├── sim_prereg.yaml          # Frozen G3 simulation parameters, seeds, thresholds
│   └── cifar_test_indices.json  # Frozen 200 stratified CIFAR-10 test indices
├── docs/
│   ├── enabling_spec.md         # Exact Phase-2 formulas, assumptions, screening & R* rules
│   └── spectral_table.csv       # Verified Eberlein constants across (d, p)
├── src/
│   ├── spectral.py              # Eberlein eigenvalues, minimax s*, sandwich constants
│   ├── estimators.py            # Proposed OptContrast, adaptive R*, 2^3 Walsh, Saunshi23-Debiased, OLS-LOF, Ridge/Lasso
│   ├── dgps.py                  # 10-step orthogonalized slice DGP ladder
│   ├── runner.py                # Process-parallel, thread-capped, checkpointed experiment runner
│   └── cifar_models.py          # Frozen-feature probes & small CNN / ResNet-9 trainers (Phase 5)
├── tests/
│   ├── test_spectral.py
│   ├── test_estimators.py
│   ├── test_dgps.py
│   └── test_theory_falsifiers.py
├── data/
│   ├── raw/                     # Immutable downloaded datasets (CIFAR-10)
│   └── processed/               # Cached frozen embeddings (cifar10_feats.npz)
├── results/
│   ├── shards/                  # Checkpointed per-DGP / per-quartet parquet shards
│   ├── pilot_smoke.parquet
│   ├── sim_main.parquet
│   ├── sim_crossover.parquet
│   ├── sim_ablations.parquet
│   ├── cifar_probe_audit.parquet
│   ├── cifar_validation_gain.parquet
│   └── cifar_cnn_audit.parquet
├── figures/
│   ├── fig_sim_*.png
│   └── fig_app_*.png
├── reports/
│   ├── g2_enabling_memo.md
│   ├── pilot_timing.json
│   ├── g3_sim_memo.md
│   ├── data_feasibility.md
│   ├── g4_app_memo.md
│   ├── g5_theory_gate.md
│   └── g6_submission_memo.md
├── theory/                      # DORMANT UNTIL GATE G5
│   ├── proofs_spectral.tex
│   └── proofs_inference.tex
└── scripts/
    ├── make_sim_figures.py
    ├── make_app_figures.py
    └── reproduce_all.sh
```

### 12.2 Schemas, Seeding, Parallelism, and Colab Fallback Policy
- **Result Parquet schema (`sim_*.parquet`, `cifar_*.parquet`):** `run_id (str), dgp_or_task (str), d (int), k (int), p (float), budget_B (int), oracle_calls (int), method (str), s (int), R (int), M (int), seed (int), r_star_true (float|null), r_star_hat (float), r_star_lo (float), r_star_hi (float), ci_lo (float), ci_hi (float), p_value (float), reject_05 (bool), var_f_hat (float), sigma2_hat (float), r2_add_hat (float|null), r2_add_screened (bool), wall_sec (float), peak_mb (float)`.
- **Seed policy:** All synthetic and real-data random streams derive from `np.random.SeedSequence([MASTER_SEED, task_hash, rep_id])` with `MASTER_SEED = 20260419`.
- **Compute & checkpointing:** Always cap BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) inside multiprocessing workers, cap workers to $\le \text{free physical cores}$ and safe RAM, and checkpoint every independent DGP shard or 4-quartet GPU batch with resume-skip logic.
- **Google Colab fallback (mandatory for any sharded Colab notebook in Phase 5):** Every Colab notebook that writes an output file (`output_file`) must include:
  ```python
  try:
      from google.colab import files
      files.download(output_file)
      print("Downloaded:", output_file)
  except Exception as e:
      print("(Not on Colab / download skipped):", e)
  ```

---

## 13. Immediate Actions (Stop at Gate G2)

Execute **only** these three bounded Phase-2 work packages on the VM to reach the next unresolved gate (**G2**). Do **not** launch full simulation sweeps, CIFAR-10 retraining, or paper drafting until Gate G2 passes.

1. **WP-2.1 (`src/spectral.py`, `tests/test_spectral.py`, `docs/spectral_table.csv`):** Implement overflow-safe exact and large-$d$ Eberlein eigenvalues on $J(d, k)$, minimax optimal exchange scale $s^*$, and spectral sandwich constants; pass brute-force $d=12$ and large-$d$ ($d = 50{,}000$) unit tests.
2. **WP-2.2 (`docs/enabling_spec.md`, `src/estimators.py`, `tests/test_estimators.py`):** Formalize and implement the three-way variance decomposition estimator, optimal $R^*$ allocation (with $M \ge 16$ floor), ratio screening rule, quartet-bootstrap/Student-$t$ inference, and all equal-budget baselines (especially replicate-debiased slice-adapted Saunshi23, OLS-LOF, and CV-Ridge/Lasso); pass unbiasedness, exact budget-accounting, and null Type-I calibration tests.
3. **WP-2.3 (`reports/g2_enabling_memo.md`, `configs/sim_prereg.yaml`):** Run the complete `pytest` suite, freeze preregistered Phase-4 simulation thresholds and seeds in `configs/sim_prereg.yaml`, and record the formal **Gate G2** decision before unlocking Phase 3.

---

## 14. References (Verified Primary Sources & Theory Mapping)

1. **Amireddy, P., Behera, A. R., Srinivasan, S., Sudan, M., & Willumsgaard, S. V. (2026).** *Low-Degree Testing Over Boolean Slices.* `arXiv:2608.21730`, https://arxiv.org/abs/2608.21730. *(Nearest neighbor in noiseless Hamming-distance slice property testing; Sec 4.3.)*
2. **Bae, J., Ng, N., Lo, A., Ghassemi, M., & Grosse, R. (2022).** *If Influence Functions are the Answer, Then What is the Question?* NeurIPS 2022, `arXiv:2209.05364`, DOI: `10.48550/arXiv.2209.05364`, https://arxiv.org/abs/2209.05364. *(TDA decomposition context; Sec 4.3.)*
3. **Dhamdhere, K., Agarwal, A., & Sundararajan, M. (2020).** *The Shapley Taylor Interaction Index.* ICML 2020, `arXiv:1902.05622`, https://arxiv.org/abs/1902.05622. *(Explicit interaction attribution contrast; Sec 4.3.)*
4. **Filmus, Y. (2016).** *An Orthogonal Basis for Functions over a Slice of the Boolean Hypercube.* *The Electronic Journal of Combinatorics*, 23(1), P1.23, `arXiv:1406.0142`, https://arxiv.org/abs/1406.0142. *(Primary mathematical source for deferred theory targets **T1** and **T2**: orthogonal Johnson-scheme decomposition and Eberlein eigenspaces.)*
5. **Hammoudeh, Z., & Lowd, D. (2024).** *Training Data Influence Analysis and Estimation: A Survey.* *Machine Learning*, `arXiv:2212.04612`, https://arxiv.org/abs/2212.04612. *(TDA taxonomy and evaluation context.)*
6. **Heidari, F., Arefin, M. R., Jaburi, L., & Rabusseau, G. (2026).** *Tensor Network Datamodels for Training Data Attribution.* `arXiv:2610.24721`, https://arxiv.org/abs/2610.24721. *(Primary recent motivation for upfront non-additivity diagnostics before fitting nonlinear datamodels; Sec 4.3.)*
7. **Heo, J., et al. (2026).** *Interaction-Aware Influence Functions for Group Attribution.* `arXiv:2605.15675`, https://arxiv.org/abs/2605.15675. *(Recent interaction-aware TDA motivation; Sec 4.2.)*
8. **Ilyas, A., Park, S. M., Engstrom, L., Leclerc, G., & Mądry, A. (2022).** *Datamodels: Predicting Predictions from Training Data.* ICML 2022, `arXiv:2202.00622`, https://arxiv.org/abs/2202.00622; official repositories https://github.com/MadryLab/datamodels and https://github.com/MadryLab/datamodels-data. *(Foundational datamodels benchmark and CIFAR-10 margin/noise-ceiling reference.)*
9. **Owen, A. B. (2006).** *Estimating Mean Dimensionality of Analysis of Variance Decompositions.* *Journal of the American Statistical Association*, 101(474), 712–721, DOI: `10.1198/016214505000001410`. *(Functional ANOVA variance-decomposition foundation.)*
10. **Owen, A. B. (2013).** *Variance Components and Generalized Sobol' Indices.* *SIAM/ASA Journal on Uncertainty Quantification*, 1(1), 19–41, DOI: `10.1137/120876782`. *(Primary source for variance-component bilinear/contrast estimators supporting **T3**.)*
11. **Park, S. M., Georgiev, K., Ilyas, A., Leclerc, G., & Mądry, A. (2023).** *TRAK: Attributing Model Behavior at Scale.* ICML 2023, `arXiv:2303.14186`, https://arxiv.org/abs/2303.14186. *(Scalable linearized additive TDA whose ceiling is $R_{\mathrm{add}}^2$.)*
12. **Saunshi, N., Gupta, A., Braverman, M., & Arora, S. (2023).** *Understanding Influence Functions and Datamodels via Harmonic Analysis.* ICLR 2023, `arXiv:2210.01072`, https://arxiv.org/abs/2210.01072. *(Primary nearest-neighbor incumbent and primary theory source for separation target **T4**, specifically Theorem 4.2 / Algorithm 1.)*
13. **Souto, H. G., & Louzada Neto, F. (2024a).** *Beyond Arbitrary Replications: A Principled Approach to Simulation Design in Causal Inference (TISCA).* `arXiv:2409.05161`, https://arxiv.org/abs/2409.05161. *(Methodological basis for power-calibrated simulation sizing in WP-3.2.)*
14. **Souto, H. G., & Louzada, F. (2024b).** *Ablation Studies for Novel Treatment Effect Estimation Models.* `arXiv:2410.15560`, https://arxiv.org/abs/2410.15560. *(Methodological basis for component-wise ablation discipline in WP-4.2.)*
15. **Sun, W., Liu, H., Kandpal, N., Raffel, C., & Yang, Y. (2025).** *Enhancing Training Data Attribution with Representational Optimization (AirRep).* `arXiv:2505.18513`, https://arxiv.org/abs/2505.18513. *(Groupwise non-additivity motivation in LLM TDA.)*
16. **Tsai, C.-P., Yeh, C.-K., & Ravikumar, P. (2023).** *Faith-Shap: The Faithful Shapley Interaction Index.* *Journal of Machine Learning Research*, 24(94), 1–42, `arXiv:2203.00870`, https://arxiv.org/abs/2203.00870. *(Game-theoretic interaction attribution contrast.)*
17. **Wang, J. T., & Jia, R. (2023).** *Data Banzhaf: A Robust Data Valuation Framework for Machine Learning.* AISTATS 2023, `arXiv:2205.15466`, https://arxiv.org/abs/2205.15466. *(Stochastic-training robustness in additive data valuation.)*
18. **Classical U-statistic & noisy-Sobol references (for deferred target T3):** Hoeffding, W. (1948), *A Class of Statistics with Asymptotically Normal Distribution*, *Annals of Mathematical Statistics*, 19(3), 293–325, DOI: `10.1214/aoms/1177730196`; Serfling, R. J. (1980), *Approximation Theorems of Mathematical Statistics*, Wiley, DOI: `10.1002/9780470316481`; *Calibration of Sobol indices estimates in case of noisy output* (`arXiv:1804.00766`, https://arxiv.org/abs/1804.00766).
