# Gate G5 Post-Empirical Impact Audit and Theory Investment Decision

**Decision:** **`GO-THEORY`** (narrow, evidence-earned 4-result theory package directly answering the hardest referee objections and elevating the verified $1/17$ minimax theorem).

---

## 1. Updated Eight-Dimension Impact Table (Backed by G3 + G4 Evidence)

| Dimension | Score (0–3) | Realized Evidence Basis |
|---|---:|---|
| Problem importance | **2.5** | Answers a first-order TDA compute triage question: whether linear datamodel failure stems from SGD noise $\sigma^2$ or irreducible non-additivity $R_*$. |
| Novelty after prior art | **2.5** | Solves Saunshi et al.'s (ICLR 2023) $W_1$-leakage bottleneck natively on $J(d,k)$ with a new **exact $1/17$ asymptotic minimax spectral distortion theorem** across all positive mixtures of 4-corner exchanges, cleanly citing Bogdanov & Wang (2020) and Bogdanov & Prakriya (2021). |
| Mechanism or insight | **3.0** | Crisp, verified mechanisms: exact degree-0/1 annihilation + $1/17$ minimax optimal scale $u^*(p) = \min(1/2, \frac{2}{3}(1-p))$ (unified across fixed & i.i.d. samplers) + two-tier separation of quantitative estimation (`OptContrast`) vs. fast detection (`Cube4`/`Cube5`). |
| Empirical advantage (G3) | **2.5** | Beats Saunshi et al. by >10×–100× in budget (max 8.7% power vs. >80% at $B=216\text{–}240$), beats published `Resample` (1/4–1/4–1/2) by $\ge 2\times$ in 47/72 settings (median 2.43×, up to 7.2× at $p=1/4$), and scales dimension-free to $d=50{,}000$. Honest crossover vs. OLS-LOF at $B > 2d$ documented. |
| Applied value (G4) | **2.5** | Across ~14,000 CIFAR-10 probes and **2,040 end-to-end ResNet-9 models**: achieves **60×–172× lower variance** than equal-budget tuned Saunshi23 on ResNet-9, discovers that **87.2%** of individual-example ResNet-9 variance is SGD noise while boundary decile 0 exhibits $3.3\times$ higher $R_*$ ($p=0.013$, $R_{\mathrm{add}}^2 = 0.920$ $[0.842, 0.989]$), shows semantic-group attribution flips to $R_{\mathrm{add}}^2 = 0.825$ (100% detection), validates logit-margin over CE-loss ($0.825$ vs. $0.556$), and predicts oracle linear-datamodel MSE at $\rho = 0.694$ ($p = 5.2 \times 10^{-30}$). |
| Generality | **2.5** | Applies to any fixed-size subset learning algorithm, arbitrary $d$ (groups or examples), any scalar output metric, and arbitrary heteroscedastic retraining noise. |
| Credibility | **3.0** | Zero hidden failures: adaptive pilot failure dropped, $M \ge 16$ / percentile-$t$ coverage boundary documented, rare-event AND/OR kurtosis limit proved exactly, and ResNet-9 $p=0.25$ under-training noise reported transparently. |
| Paper coherence | **2.5** | Single crisp scientific question, tight 2-tier methodology (minimax quartets + $2^q$ Walsh cubes), and clean alignment between theory, simulations, and CIFAR-10 evidence. |

---

## 2. Final One-Sentence Contribution & Incumbent Defense

- **One-sentence contribution:** We establish a dimension-free, replicate-debiased slice-exchange framework on the Johnson scheme $J(d, k)$—anchored by a sharp $1/17$ asymptotic minimax spectral distortion theorem unifying deterministic and randomized minimax quartets alongside $2^q$ Walsh cubes for fast detection—that separates additive signal, irreducible non-additivity $R_*$, and SGD noise $\sigma^2$ with 60×–172× lower variance than equal-budget noise-stability estimators on CIFAR-10 ResNet-9.
- **Why not use Saunshi et al. (2023) or OLS-LOF?** OLS-LOF is algebraically infeasible whenever $B \le 2d$ (including all realistic $d = 50{,}000$ neural audits), while Saunshi et al.'s 2-point noise-stability estimator fails to annihilate degree-1 main effects $W_1$, leaking $O(W_1^2/n)$ variance that causes 45%–53% negative estimates and 172× higher per-point variance on CIFAR-10 ResNet-9 at $B \approx 512$.

---

## 3. Retained Phase-7 Theory Targets (All Load-Bearing; Zero Decorative Bloat)

| Target | Exact Scope | Source Foundation | Referee Objection Answered |
|---|---|---|---|
| **Theorem 1** | Exact Johnson-scheme spectral decomposition $\lambda_\ell(a,b) = 4[1-\mu_\ell(a)-\mu_\ell(b)+\mu_\ell(a+b)]$, finite-$d$ cubic bound, and **sharp $1/17$ asymptotic minimax spectral distortion** over all positive mixtures of 4-corner exchanges ($p \in [1/4, 1/2]$), attained by both deterministic $s^*$ and i.i.d. $u^*(p)$. | Filmus (2016, `arXiv:1406.0142`), Lemma 4.3; AM–GM & coupling tail bound ([why_thirds_matches.md](../theory/why_thirds_matches.md)). | Proves why tuning one exchange scale is minimax optimal and why randomized thirds/splits share the same $1/17$ limit. |
| **Proposition 2** | Exact single-swap collapse $\lambda_2 = \Theta(d^{-2})$, complementary-half odd-degree blind spot ($\lambda_{2m+1} \equiv 0$), and $2^q$-cube contrast-per-vertex density $(2^q - q - 1)/2^q$. | Filmus (2016); Eberlein complementation symmetry; Walsh-Hadamard orthogonality. | Explains why naive swaps fail and why $2^q$ cubes complement quartets for pure detection. |
| **Theorem 3** | Exact finite-sample unbiasedness of $(\hat{Q}, \hat{\sigma}^2, \widehat{\operatorname{Var}}(f))$ under heteroscedasticity, exact variance $\operatorname{Var}(\hat{Q})$, sub-exponential Bernstein concentration, joint CLT / Fieller ratio validity, and explicit rare-event (8-way AND) kurtosis lower bound. | Hoeffding (1948) U-statistics; Serfling (1980) Ch. 5; exact inclusion-exclusion ([rare_event.py](../scripts/rare_event.py)). | Validates all reported CIs, null tests, and honest fourth-moment scope conditions. |
| **Proposition 4** | Exact $(a, b)$-invariance of 4-corner contrast variance vs. $\Omega(W_1^2 / n)$ variance scaling of centered 3-node 2-point noise-stability estimators on fixed distances (with honest note on the persistent $1/17$ spectral interval). | Saunshi et al. (ICLR 2023, `arXiv:2210.01072`), §3.2; exact slice variance algebra. | Answers the #1 referee objection comparing against Saunshi et al. (2023) without overclaiming an invalid $\varepsilon^{-3}$ lower bound on degree-2 functions. |

**Dropped targets:** Two-stage adaptive $R^*$ optimality (empirically underperformed at $B \le 512$) and unconditional $\Omega(\varepsilon^{-3})$ lower bound on pure quadratic functions (disproved in Phase 4).
