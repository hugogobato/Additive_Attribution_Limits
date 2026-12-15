# Phase 2 specification

## Target and observation unit

A unit is one example when $d=N$, or one declared group for a group audit. Changing units changes the projection. Fix a response, query, training recipe and uniform size-$k$ sampling law on $[d]$, with $2\le k\le d/2$ after complementation. Write $Y=f(S)+\epsilon$ where $f(S)=E[Y\mid S]$ averages over the seed distribution. Conditioning on a common fixed initialization changes this target and still requires fresh remaining randomness. All oracle calls use independent randomness given their designs, including repeated vertices. Each response is scalar. Inputs are unordered index arrays and integer seeds. No responses may be shared across independent blocks.

Write $W_j$ for squared slice projection norms in the degree spaces of Filmus (2016, see research_plan.md §14). Then $V=\operatorname{Var}(f)=W_1+R_*$, $R_*=\sum_{j\ge2} W_j$, and $\operatorname{Var}(Y)=V+\sigma^2$ with $\sigma^2=E[\operatorname{Var}(Y\mid S)]$. The intercept is included in the additive projection. When $V>0$, its ceiling is $1-R_*/V$.

## Spectral calibration and its limits

A uniform random permutation gives the first $k$ indices as base. Swap either of two disjoint groups of $s$ indices with equally sized disjoint groups from its complement, independently toggling the two switches. Each vertex is uniform by relabeling. With signs $(1,-1,-1,1)$ the additive contribution vanishes pointwise. Let $D_0$ be the noiseless contrast. Each of the four edges is uniform at distance $s$, each diagonal at $2s$, so

$$Q=E[D_0^2]=\sum_j\lambda_j W_j,\qquad
\lambda_j=4-8\mu_j(s)+4\mu_j(2s).$$

For distance $r$ the eigenvalue $\mu_j$ is the signed probability that $j$ disjoint pairs initially split by the base remain split. Apply the distance operator to a product of indicator differences, evaluated at an anchor with each difference equal to one. If $i$ pairs reverse and the other pairs stay put the sign is $(-1)^i$. Thus

$$\mu_j(r)=\frac{\sum_i(-1)^i {j\choose i}{k-j\choose r-i}{d-k-j\choose r-i}}
{{k\choose r}{d-k\choose r}}.$$

For reproducibility, the degree recurrence follows by expanding $r\mu_j$ in orthogonal distance polynomials. Under the distance law from a uniform second set these have squared norms $1/m_j$, with $m_j={d\choose j}-{d\choose j-1}$, by taking traces of products of the degree projectors. Inclusion-exclusion over the paired indicators, or expanding the sum above, gives leading coefficient $(-1)^j{d+1-j\choose j}/(j!{k\choose j}{d-k\choose j})$. Multiplication by $r$ is self-adjoint and raises degree by one, hence only three terms occur. Matching leading coefficients, symmetry and the value at zero gives

$$r\mu_j=A_j(\mu_j-\mu_{j+1})+C_j(\mu_j-\mu_{j-1}),\quad
A_j=\frac{(k-j)(d-k-j)(d+1-j)}{(d-2j)(d+1-2j)},\quad C_j=A_{j-1}m_{j-1}/m_j,$$

with $C_0=0$. The code uses integer arithmetic for the prefix. For very local swaps, stepping in distance uses the single-swap neighbor counts $r^2,(k-r)(d-k-r)$ toward and away from the anchor and eigenvalue gap $j(d+1-j)$ for the unnormalized walk. Complementing the neighbor on a half slice multiplies the eigenvalue by $(-1)^j$.

To bound a discarded tail, first flip bits independently with probabilities $a=r/k$ inside and $b=r/(d-k)$ outside. Conditioning both flip counts to equal $r$ gives the target law. Each count is at its binomial mode with probability at least the reciprocal of its support size. All pairs must stay split, so
$|\mu_j|\le(k+1)(d-k+1)[(1-a)(1-b)+ab]^j$.
The vector evaluator zeros terms only beyond this bound falling below $\exp(-40)$. The scalar evaluator uses exact integer ratios through $d=5000$, with final float rounding. Returned constants have floating precision.

Let $L,H$ be the minimum and maximum nonlinear weights. For $L>0$, $Q/H\le R_*\le Q/L$ is sharp given $Q$ alone, by pure-degree signals. The full conditional response law contains more information. A scalar $Q/c$ has worst absolute relative bias $\max(|L/c-1|,|H/c-1|)$ for $R_*>0$. Equalizing endpoints gives $c=(L+H)/2$ and bias bound $(H-L)/(H+L)$. This bound concerns expectation, with sampling error additional.

The search minimizes $H/L$ over **equal** integer swaps. The average eigenvalue with multiplicities is 4, since the two positive-distance transition matrices have zero trace. Therefore $H\ge4$ and $L\le\min(\lambda_2,\lambda_3)$ when both exist. Starting with the rounded rule, prune a candidate only when this upper bound on $L$ plus $10^{-11}$ is below 4 divided by the incumbent ratio. All remaining degrees are evaluated. This excludes unequal swaps and mixtures from the optimality claim.

For fixed degree and $x=s/[k(1-k/d)]$ at fixed limiting fraction $p$, sampling finitely many bits converges to independent flips. Hence $\mu_j(s)\to(1-x)^j$ and $\mu_j(2s)\to(1-2x)^j$. For the limiting sequence, consecutive contrast weights differ by $8x[(1-x)^j-(1-2x)^j]$, nonnegative for $x\le2/3$. Here the minimum is $8x^2$ and supremum 4. For $2/3<x<1$ the cubic weight $24x^2(1-x)$ decreases and the supremum is at least 4. At $x=1$ odd degrees vanish. This proves the limiting-sequence rule $x=\min(2/3,1/[2(1-p)])$. It gives no uniform finite rounding guarantee. For example the limiting quartic weight at $2/3$ is $4(1-1/81)$.

## Estimation

Use $M$ independent blocks, $v$ vertices and $R\ge2$ runs per vertex. Define $U(z)=\bar z^2-s_z^2/R$, where $s_z^2$ uses $R-1$ degrees of freedom. This is the mean over all ordered distinct replicate products. With $D_{ma}$ the observed contrast at replicate $a$, set $q_m=U(D_m)$ and $\widehat Q=M^{-1}\sum_m q_m$. For multiple orthogonal rows sum their individual scores. The noise estimator averages the within-vertex sample variances. Put $b_m$ equal to the mean response in block $m$ and $a_m$ equal to the mean of $U(Y_{mi})$ over its vertices. Use

$$\widehat V=M^{-1}\sum_m a_m-
\frac{\sum_{m\ne n}b_m b_n}{M(M-1)}.$$

The first term targets $E[f^2]$ by replicate independence. Cross-block independence makes the second target $(Ef)^2$ despite within-block dependence. The code subtracts a common grand mean for arithmetic stability, which cancels algebraically. Noise, $V$ and $Q$ are unbiased even with heteroscedasticity. Report $\widehat Q/c$, $\widehat V-\widehat Q/c$ for the residual and additive components, respectively, and the two plug-ins $\widehat Q/H,\widehat Q/L$ sorted for negative scores. These endpoints omit sampling uncertainty. At a blind degree report an infinite upper endpoint and a degree-two-scaled diagnostic only.

For a quartet, put $u=\operatorname{Var}(D_{ma}\mid\text{design})$. Expand $q_m-D_0^2$ into twice $D_0$ times mean noise and an average of distinct noise products. These are uncorrelated. Only identical or reversed pairs contribute to the latter variance. Thus
$$M\operatorname{Var}(\widehat Q)=
\operatorname{Var}(D_0^2)+4E[uD_0^2]/R+2E[u^2]/[R(R-1)].$$
For $u=4\sigma^2$ and used budget $B=4MR$ this is
$$\operatorname{Var}(\widehat Q)=\frac4B[R\operatorname{Var}(D_0^2)+16\sigma^2Q+32\sigma^4/(R-1)].$$
Differentiation gives the continuous optimum $1+\sqrt{32\sigma^4/\operatorname{Var}(D_0^2)}$ for positive moments. Integer rounding, unused calls, pilot uncertainty and optimizing power can change the answer.

Adaptive uses $\lfloor0.15 B/8\rfloor$ pilot quartets with two runs. Estimate $\operatorname{Var}(D_0^2)$ by pilot sample variance of scores minus $8\widehat{\sigma^2}\widehat Q+16(\widehat{\sigma^2})^2$, flooring the result at $10^{-12}$. This plug-in is heuristic. Round the optimum and clip to $[2,\lfloor B_{\rm rem}/64\rfloor]$. Discard pilot observations for inference and charge them to budget. If fewer than two pilot blocks or 16 main quartets would remain, skip pilot and use two runs when feasible, otherwise flag infeasible. Fixed designs use $\lfloor B/(vR)\rfloor$ independent blocks. At least three are required by the joint estimator for jackknifing. Gaussian detection alone can use one.

## Inference

For iid Gaussian homoscedastic errors with positive variance and $h$ orthogonal contrast rows of squared norm $a$, use
$$F=\frac{R\sum_{m,j}\bar D_{mj}^2/(aMh)}{\sum_{m,i,r}(Y_{mir}-\bar Y_{mi})^2/[Mv(R-1)]}.$$
Under additivity the numerator and denominator divided by $\sigma^2$ are independent normalized chi-squares by orthogonality of Gaussian means and within-cell residuals. Use the upper tail with $Mh,Mv(R-1)$ degrees of freedom. Under a fixed design alternative the noncentrality is $R\sum_{m,j}D_{0,mj}^2/(a\sigma^2)$. When all replicates coincide, zero contrasts imply $p=1$ and a nonzero contrast rules out the deterministic additive null. The implementation treats contrasts within $10^{-11}$ times the largest absolute observation times maximum row 1-norm as cancellation error in that deterministic case.

For independent, conditionally centrally symmetric error vectors, split replicate indices into two disjoint halves (second gets any extra run). Take the dot product of the two contrast mean vectors in each block. Under additivity each score is symmetric by flipping one half. Compare the sum to 999 independent random block-sign sums with ties included and the observed statistic counted once in numerator and denominator. The resulting randomization test is conservative at ties. No such guarantee is asserted for asymmetric errors.

For sampling intervals use the mean score plus or minus the two-sided 97.5th Student quantile times its block SE. Alternatives resample whole scores 1,999 times for BCa or studentized percentile intervals. The latter inverts quantiles of centered bootstrap means divided by bootstrap SE, returning missing limits if over 5% have zero SE. Transform score limits $(l,h)$ to $(l/H,\max(0,h)/L)$ for the residual, retaining a negative lower limit. These intervals are approximate even at $M=16$.

Estimate covariance of $(\widehat Q,\widehat V)$ by sample covariance of $(q_m,M\widehat V-(M-1)\widehat V_{-m})$ divided by $M$. Screen when $\widehat V\le2\,SE(\widehat V)$ or $L=0$. In screened cases report the unnormalized result and flag the ratio. Otherwise estimate $1-\widehat Q/(c\widehat V)$. Invert $(\widehat Q-t\widehat V)^2\le t_{.975,M-1}^2\widehat{\operatorname{Var}}(\widehat Q-t\widehat V)$ over real $t$, using the whole line if the leading coefficient is nonpositive. The delta option uses gradient $(1/\widehat V,-\widehat Q/\widehat V^2)$. Map the resulting ratio interval through $1-t/\lambda$ over both spectral endpoints. Coverage after selection needs separate evaluation.

## Comparators

SingleSwap uses $s=1$, SeedContrast $\max(1,\lfloor k/4\rfloor)$ and CompHalf $\lfloor k/2\rfloor$. For even $k=d/2$ the last kills every odd degree. WalshCube uses three switches of size $\lfloor k/3\rfloor$, charging all eight vertices, with orthonormal Walsh rows of orders two and three. Summing their squared coefficients gives weights $4-6\mu_j(s)+2\mu_j(3s)$ by grouping distances. Unreplicated uses raw squared contrasts and is an intentionally biased control.

The slice adaptation of Saunshi et al. (2023, plan §14) interpolates centered stability at requested correlations $0,\rho,2\rho$ using nearest integer distances to $(1-\rho_i)k(d-k)/d$. Recompute actual correlations. Repeated or zero distances are infeasible. Each independent block spends 12 calls on three independently drawn pairs with both endpoints replicated twice. Estimate each stability by sample covariance across blocks of replicate means. Subtract the interpolating quadratic's derivative at zero from the pooled replicate-debiased variance at correlation one. Use delete-one block pseudovalues for approximate Student inference. Degree one cancels in expectation, while finite-distance and higher-degree bias can remain. Default $\rho=1/8$, wider grid $\rho=1/4$. Report oracle sensitivity separately as specified in the config.

Regression uses $\lfloor B/2\rfloor$ independent masks with two runs each. For more masks than $d$, OLS includes the intercept through the constant row sum of the design. Compare twice the residual mean square of mask means to pooled within-mask variance by a Gaussian F test with residual and mask degrees of freedom. The estimated conditional lack of fit is residual mean square minus half the within-mask variance. Ridge and Lasso train on the first 75% of masks rounded down using internal leave-one-out and five-fold CV respectively, with penalties frozen in the config. Average distinct replicate residual products on untouched masks. This estimates trained prediction risk. A separate prediction p-value cannot establish nonadditivity. None of these regression risk estimates is generally unbiased for the population projection residual.
