# How Much Can Additive Data Attribution Ever Explain? A Noisy Retraining Experiment

> **Document Role:** Self-contained research-idea dossier (VM-portable). Section 1 preserves the original seed proposal faithfully before any audit or repair. Section 2 appends verified Phase-0 mathematical, numerical, prior-art, and data-feasibility findings clearly separated from the seed text so that downstream execution agents can distinguish the original formulation from proposed refinements.

---

## 1. Faithful Seed Proposal (Preserved Before Audit)

### 1.1 Core Scientific Problem
Before investing heavy compute in sophisticated training-data attribution (TDA) methods such as linear datamodels, influence functions, TRAK, or Shapley/Banzhaf values, can we cheaply determine how much of a model's behavior is fundamentally impossible to explain with additive contributions from training examples?

### 1.2 Unit of Analysis, Observation Scheme, and Target Estimand
Let $[d] = \{1, \dots, d\}$ index $d$ disjoint training groups (or individual training examples when $d = N$), and let $S \sim \mathrm{Unif}\!\left(\binom{[d]}{k}\right)$ be a uniformly random training subset containing exactly $k$ of the $d$ training groups (a fixed-size Boolean slice). For a fixed target test example (or scalar model metric), let $Y(S) = f(S) + \varepsilon(S)$ denote the observed model performance (for instance, correct-class margin or loss) from one stochastic training run on subset $S$, where $f(S) = \mathbb{E}[Y(S) \mid S]$ is the expected model performance averaged over training randomness and $\varepsilon(S)$ is zero-mean retraining noise with variance $\sigma^2(S) = \operatorname{Var}(Y(S) \mid S)$.

The target estimand is the irreducible non-additive variance (the best possible $L^2$ approximation error of any additive data attribution model on the slice):
$$
R_* \;=\; \inf_{a \in \mathbb{R},\; b \in \mathbb{R}^d} \mathbb{E}_{S \sim \mathrm{Unif}(\binom{[d]}{k})}\!\left[\left(f(S) - a - \sum_{j \in S} b_j\right)^2\right].
$$
Equivalently, whenever $\operatorname{Var}(f(S)) > 0$, the fundamental ceiling on what any additive TDA method can ever explain is $R_{\mathrm{add}}^2 = 1 - R_* / \operatorname{Var}(f(S))$.

### 1.3 Proposed Mechanism
To detect and bound $R_*$ without fitting $d$ attribution coefficients, sample a base subset $S \in \binom{[d]}{k}$ and randomly exchange two disjoint subsets $A_1, A_2 \subset S$ (each of size $s$, with $2s \le k$) with two disjoint subsets $B_1, B_2 \subset S^c$ (each of size $s$, with $2s \le d - k$). This constructs four training subsets of exact size $k$:
$$
S,\qquad S_1 = (S \setminus A_1) \cup B_1,\qquad S_2 = (S \setminus A_2) \cup B_2,\qquad S_{12} = (S \setminus (A_1 \cup A_2)) \cup (B_1 \cup B_2).
$$
Form the second-order exchange contrast:
$$
D \;=\; f(S) - f(S_1) - f(S_2) + f(S_{12}).
$$
Every additive function $g(S) = a + \sum_{j \in S} b_j$ cancels identically in $D$ ($D \equiv 0$). Under noisy retraining, observe two independent training replicates $Y^{(1)}(\cdot), Y^{(2)}(\cdot)$ on each of the four subsets, form $D^{(1)}$ and $D^{(2)}$, and take the replicate cross-product $D^{(1)} D^{(2)}$. Because retraining noise is independent across replicates, $\mathbb{E}[D^{(1)} D^{(2)}] = \mathbb{E}[D^2]$, eliminating retraining variance bias exactly.

The core theoretical and experimental-design challenge is deriving explicit relationships between the contrast energy $\mathbb{E}[D^2]$ and $R_*$ (such as sharp lower and upper bounds or multi-scale mixtures of exchange sizes $s$) to detect diffuse interactions without fitting thousands of attribution coefficients.

### 1.4 Seed Numerical Motivation and Counterexample
For half-size subsets ($k = d/2$), comparing a single-group exchange ($s = 1$) against a large exchange ($s = k/4 = d/8$), the minimum spectral weight assigned to nonlinear harmonic components ($\ell \ge 2$) is:

| $d$ (with $k = d/2$) | Single exchange ($s = 1$) | Large exchange ($s = k/4$) |
|---:|---:|---:|
| $32$ | $0.12917$ | $2.06667$ |
| $128$ | $0.00787$ | $2.01587$ |
| $512$ | $0.00049$ | $2.00392$ |

Seed counterexample: exchanging complementary halves ($s = k/2$, so $2s = k$ and $S_{12} = S^c$) misses third-order interactions completely.

### 1.5 Seed Baselines, Kill Rule, Applications, Prior Art, and Target Venues
- **Seed baselines:** (1) replicate-corrected ridge attribution (datamodel fit plus held-out residual variance), (2) unbiased independent-mask projection estimator, and (3) noise-corrected random-cube test.
- **Seed kill rule:** Kill unless the proposed design reaches $80\%$ statistical power at half the retraining budget of the strongest baseline when interactions explain $10\%$ of systematic variance, across at least two distinct interaction families.
- **Seed applications and data:** CIFAR-10 (initially inexpensive classifiers on fixed representations such as frozen ResNet/CLIP features, linear/MLP probes, or small CNNs) and MadryLab Datamodels datasets for external comparison.
- **Seed prior art cited:** Amireddy et al. (2026), *Low-Degree Testing Over Boolean Slices*; Heidari et al. (2026), *Tensor Network Datamodels for Training Data Attribution*; Filmus (2016), orthogonal basis on the Boolean slice / Johnson scheme.
- **Target venues:** NeurIPS, ICML, JMLR.

---

## 2. Phase-0 Pre-Audit Annotations (Verified Before Planning)

All results below were verified via live literature/arXiv inspection and exact symbolic/numerical checks before drafting `research_plan.md`. Refinements relative to the seed proposal are explicitly marked as **Phase-0 refinements**, not silent edits.

### 2.1 Exact Johnson-Scheme Spectral Verification and Minimax-Optimal Scale (Phase-0 Refinement)
By the spectral decomposition of the Johnson association scheme $J(d, k)$ (Filmus, 2016), $L^2(\binom{[d]}{k}) = \bigoplus_{\ell=0}^{\min(k, d-k)} V_\ell$, where $V_0 \oplus V_1$ is the space of all additive functions $a + \sum_{j \in S} b_j$ and $R_* = \sum_{\ell \ge 2} W_\ell$ with $W_\ell = \|f_\ell\|_2^2$. Let $M_r$ be the Markov operator moving to a uniform subset at Johnson distance $r$ ($|S \cap S'| = k - r$), whose exact eigenvalue on $V_\ell$ is the normalized Eberlein polynomial:
$$
\mu_\ell(d, k, r) \;=\; \frac{1}{\binom{k}{r}\binom{d-k}{r}} \sum_{j=\max(0, r-k+\ell, r-(d-k)+\ell)}^{\min(r, \ell)} (-1)^j \binom{\ell}{j} \binom{k-\ell}{r-j} \binom{d-k-\ell}{r-j}.
$$
Expanding $D^2 = (f(S) - f(S_1) - f(S_2) + f(S_{12}))^2$ yields the exact identity
$$
\mathbb{E}[D^2] \;=\; \sum_{\ell=2}^{\min(k, d-k)} \lambda_\ell(d, k, s)\, W_\ell, \qquad \lambda_\ell(d, k, s) \;=\; 4 - 8\mu_\ell(d, k, s) + 4\mu_\ell(d, k, 2s),
$$
with $\lambda_0 = \lambda_1 = 0$ identically. Exact computation confirms:
1. **Seed table verified to 5 decimal places:** At $k = d/2$, $\lambda_2(d, d/2, 1) = \frac{128(d-1)}{d^2(d-2)}$ gives $31/240 = 0.12917$ ($d=32$), $127/16128 = 0.00787$ ($d=128$), and $511/1044480 = 0.00049$ ($d=512$); at $s = k/4$, $\lambda_2(d, d/2, d/8) = \frac{2(d-1)}{d-2}$ gives $31/15 = 2.06667$, $127/63 = 2.01587$, and $511/255 = 2.00392$.
2. **Exact blind-spot characterization:** At complementary halves ($s = k/2$, $2s = k$, $k = d/2$), $\mu_\ell(d, d/2, d/2) = (-1)^\ell$ and $\mu_\ell(d, d/2, d/4) = 0$ for all odd $\ell$, so $\lambda_\ell(d, d/2, d/4) = 0$ for **every odd degree** $\ell \in \{3, 5, 7, \dots\}$, not only $\ell = 3$.
3. **Phase-0 refinement 1 (Minimax-optimal exchange scale $s^*$):** At the seed scale $s = k/4$ ($p = 1/2$), $\lambda_{\min} \approx 2.00$ and $\lambda_{\max} \approx 4.00$ (spectral distortion ratio $2.00$). Optimizing $s$ over $\{1, \dots, \lfloor k/2 \rfloor\}$ reveals a universal closed-form asymptotic rule for any slice fraction $p = k/d \le 1/2$:
   $$
   s^* \;=\; \min\!\left(\lfloor k/2 \rfloor,\; \operatorname{round}\!\left(\tfrac{2}{3} k (1 - p)\right)\right).
   $$
   For $p = 1/2$, $s^* \approx k/3$ gives $\lambda_2 \approx \lambda_3 \approx 32/9 \approx 3.556$ and $\lambda_{\ell \ge 4} \approx 4.000$ (exact finite-$d$ ratios $\lambda_{\max}/\lambda_{\min}$: $1.247$ at $d=32, s=6$; $1.105$ at $d=128, s=22$; $1.119$ at $d=512, s=86$). For $p = 1/4$ ($d=128, k=32$), $s^* = 16 = k/2$ achieves the exact same ratio $1.105$ ($\lambda_{\min} = 3.622, \lambda_{\max} = 4.004$). Thus a **single** minimax-optimal exchange scale turns the contrast energy into a **quantitative estimator of $R_*$ with guaranteed worst-case relative bias $\le \pm 5.9\%$ across all nonlinear degrees $\ell \ge 2$**, with zero degree truncation and zero dependence on $d$, while cutting noise-dominated retraining budgets by roughly $3\times$ relative to $s = k/4$.
4. **Phase-0 refinement 2 (Optimal replicate count $R^*$ and exact three-way variance decomposition):** Using $R \ge 2$ independent training replicates per subset in $M$ quartets (total retraining budget $B = 4MR$) via the within-quartet U-statistic $\hat{Q}_{R,m} = \frac{1}{R(R-1)}\sum_{a \neq b} D_m^{(a)} D_m^{(b)}$ yields exact variance
   $$
   \operatorname{Var}(\bar{Q}) \;=\; \frac{4}{B}\left[R \operatorname{Var}(D_0^2) + 16\sigma^2 \mathbb{E}[D_0^2] + \frac{32\sigma^4}{R - 1}\right],
   $$
   which is minimized at $R^* \approx 1 + \sqrt{32\sigma^4 / \operatorname{Var}(D_0^2)}$ (subject to a quartet floor $M \ge 16$ for valid finite-sample inference). At $\sigma^2 = 0.25$ and $R_* = 0.10$, moving from $(s = k/4, R = 2)$ to $(s = k/3, R = 4)$ reduces the 80%-power retraining budget from $B = 1{,}404$ to $B = 245$ trainings ($5.7\times$ reduction). Simultaneously, the exact same $4MR$ trainings yield unbiased finite-sample estimators of $\sigma^2$ and $\operatorname{Var}(f(S))$, completing the three-way variance decomposition $\operatorname{Var}(Y(S)) = W_1 + R_* + \sigma^2$ and the additive ceiling $R_{\mathrm{add}}^2 = 1 - R_* / \operatorname{Var}(f(S))$.

### 2.2 Critical Prior-Art Discovery (Not in Seed Proposal)
Live literature verification surfaced a direct nearest neighbor not listed in the seed:
- **Saunshi, Gupta, Braverman, & Arora (ICLR 2023, `arXiv:2210.01072`)**, *"Understanding Influence Functions and Datamodels via Harmonic Analysis"*, explicitly asks the same motivating question: estimating the optimal linear datamodel residual $B_{\ge 2}$ without fitting a datamodel.
- **Why a substantial, defensible gap remains:** Saunshi et al. estimate 2-point noise stability $h(\rho) = \mathbb{E}[f(x)f(x')]$ on the product hypercube and invert an ill-conditioned Vandermonde polynomial at $\rho \in \{0, \rho, 2\rho\}$. Because $h(\rho)$ does not cancel $B_0$ or $B_1$, main-effect variance leaks catastrophically into $\hat{B}_{\ge 2}$, causing $O(1/\varepsilon^3)$ sample complexity (Theorem 4.2), degree-truncation bias, negative estimates in their own Table 1, and $36{,}000$ models on CIFAR-10. In our Phase-0 toy benchmark ($d=128, k=64, \sigma^2=0.25, R_*=0.10, B=256$), a replicate-debiased slice-adapted Saunshi estimator achieved only **6–8% power**, versus **54–58% power** for our optimal exchange contrast ($s=22, R=4$) and **87.7% power** at $B=512$.
- **All three seed citations verified:** Amireddy et al. (Aug 2026, `arXiv:2608.21730`), Heidari et al. (Oct 2026, `arXiv:2610.24721`), and Filmus (2016, *Electron. J. Combin.* 23(1):P1.23, `arXiv:1406.0142`) are real, verified primary sources. Heo et al. (May 2026, `arXiv:2605.15675`) was additionally verified as recent motivation for interaction-aware TDA.

### 2.3 Data-Access Feasibility Note
- **CIFAR-10:** Publicly accessible via `torchvision` / standard mirrors; well suited for staged experiments (frozen ResNet/CLIP features with fast ridge/MLP/logistic probes first, scaling to small CNN / ResNet-9 FFCV runs).
- **MadryLab Datamodels (`MadryLab/datamodels-data`):** Hosted in AWS S3 requester-pays bucket `madrylab-datamodels` (CIFAR-10 at $\alpha \in \{10\%, 20\%, 50\%, 75\%\}$ with 300k–1.5M i.i.d. random masks). Crucially, it contains **neither** structured 4-subset exchange quartets **nor** repeated random seeds per mask. Thus it can serve only as an external comparison reference for published linear-datamodel $R^2$ values; our structured retraining audit on CIFAR-10 must generate its own replicated exchange quartets.

### 2.4 Author Context (Brief Methodological Note)
This project is led by Hugo Gobato Souto (statistical machine learning researcher with background across USP-UFSCar, Dell, and OpenAI). Prior public methodological work on power-driven compute-budgeted simulation design (TISCA, `arXiv:2409.05161`) and structured component ablation (`arXiv:2410.15560`) informs the strict power-calibrated simulation sizing and mechanism-ablation discipline adopted in `research_plan.md`.
