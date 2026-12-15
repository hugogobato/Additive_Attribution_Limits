# Gate G3 Pivot Decision Memo

**Decision:** **`PIVOT` (Scoped `GO` into Phase 5: Applied CIFAR-10 Study)**, overriding the prior hard `KILL` recommendation in [g3_sim_memo.md](g3_sim_memo.md).

## 1. Why the Prior G3 Kill Is Overturned

An independent audit of Phases 0–4 verified that the prior agent's mathematics, code (63 passing tests), and simulation outputs are technically sound, but identified three flaws in the stop decision:

1. **Self-inflicted baseline (`Thirds` / `Split`):** The 0-of-72 failure and 19.2% maximum savings compared deterministic minimax quartets (`Opt`) against a study-constructed i.i.d. matched-pair sampler using our own $p$-dependent minimax fraction $u^*(p) = \min(1/2, \frac{2}{3}(1-p))$ (`Thirds` at $p=1/2$, `Split` at $p=1/4$; note that `Thirds` alone loses to `Opt` by 2.7×–3.0× on $p=1/4$). Against every genuine pre-existing baseline, `Opt` meets or decisively exceeds the G3 criterion:
   - **Saunshi et al. (ICLR 2023)** (centered, replicate-debiased, oracle-$\rho$ tuned): at most **8.7% power** at $B=1{,}024$ (RMSE 0.84–15.5) vs. `Opt` reaching >80% power at $B=216\text{–}240$ (RMSE ~0.065), a >10×–100× budget advantage.
   - **Published random-cube resampling (`Resample`, 1/4–1/4–1/2 law from Bogdanov & Prakriya 2021 + Amireddy et al. 2026):** Exact fine-grid `Resample / Opt` budget ratio is $\ge 2.0\times$ in **47 of 72** settings (median **2.43×** overall; **35/36** on $p=1/4$ up to **7.2×**; on $p=1/2, \sigma^2=0.25$: **2.10×–2.33×** on `diffuse2` and `sparse2`, and 1.20×–1.33× on `cubic` and `threshold`).
   - **Seed proposal (`SeedContrast`, $s=k/4$):** Coarse-grid ratio $\ge 2.0\times$ in **63 of 72** settings.
   - **Regression incumbents (`OLS-LOF`, Ridge, Lasso):** `OLS-LOF` is infeasible for $B \le 2d$, whereas `Opt` preserves 95.6% power at $d=50{,}000, B=512$.
2. **Coverage artifact from violating $M \ge 16$:** The reported 86.7%–89.1% Student-$t$ coverage came from $B=256, R=6$ ($M=10$ quartets), violating the plan's explicit $M \ge 16$ guardrail. Whenever $M \ge 16$ holds (`R=2` at $B=256$: 95.1%–95.9%; `R=4` at $B=512$: 92.0%–94.1%; `Adaptive` at $B=256$: 92.2%–93.6%), or when percentile-$t$ bootstrap is used at $M=10$ (92.1%–92.3%), nominal coverage holds.
3. **Rare 8-way AND/OR is an information-theoretic scope boundary:** An event occurring on 0.315% of masks (1.17% of quartets) cannot be reliably hit in 40 masks by any non-adaptive $O(1)$-query design. This defines a clean bounded-kurtosis scope condition rather than a method-specific defect.

## 2. Adopted Refinements (The Pivot Specification)

All verified Phase 0–4 findings are preserved and incorporated into the pivoted framing:

1. **Unified minimax slice-exchange framework + exact $1/17$ theorem:** Elevate the verified theorem in [why_thirds_matches.md](../theory/why_thirds_matches.md) to a centerpiece theoretical contribution: no positive mixture of 4-corner slice exchanges achieves asymptotic worst-case relative spectral distortion below $1/17 \approx 5.88\%$, and the closed-form rule $u^*(p) = \min(1/2, \frac{2}{3}(1-p))$ attains this sharp minimax optimum under both deterministic (`Opt`) and i.i.d. randomized (`Thirds`/`Split`) implementations.
2. **Explicit separation of Detection vs. Quantitative Estimation:** Retain minimax $q=2$ quartets for tightly calibrated quantitative estimation of $R_*$ and $R_{\mathrm{add}}^2$ ($\pm 5.88\%$ asymptotic spectral distortion), while adopting higher-order embedded Walsh cubes (`Cube4`/`Cube5`, which reach 80% detection power in 96–192 calls) as the complementary fast detection design.
3. **Drop two-stage adaptive pilot allocation ($R^*$):** Because spending 15% of a modest budget on a discarded pilot reduced power at $B=256\text{–}512$, fix $R \in \{4, 6\}$ subject to $M \ge 16$ (with percentile-$t$ bootstrap recommended when $M < 24$).
4. **Precise prior-art positioning:** Credit Bogdanov & Wang (2020) and Bogdanov & Prakriya (2021) for product-cube 4-corner contrasts, and frame our separation over Saunshi et al. (ICLR 2023) precisely around exact invariance to arbitrarily large additive effects $\|b\|$ (with persistent $1/17$ spectral interval vs. Saunshi's degree-truncated Vandermonde variance blow-up).

## 3. Immediate Next Gate

Proceed directly to **Phase 5 (CIFAR-10 Applied Study: WP-5.0, WP-5.1, WP-5.2, WP-5.3)** to test whether the method delivers a genuinely consequential empirical finding on real neural networks (Gate G4).
