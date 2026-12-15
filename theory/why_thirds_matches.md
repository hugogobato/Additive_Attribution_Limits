# What the exchange scale can and cannot buy

This is a check of the proposed mechanism at G3. The quantity minimized is worst relative **population bias** after a single scalar rescaling. Power, uncertainty and computation are different criteria.

## A common limit for fixed and random exchanges

Let d tend to infinity with k/d tending to p in [1/4,1/2], k ≤ d/2. Let h = d−k, t = kh/d. Choose nonnegative integers a,b with a+b ≤ k, independently of the response, then draw the four corners by uniform disjoint exchanges of sizes a,b. A design can randomize the sizes. Write Q for its expected squared noiseless contrast. Allow nonnegative mixtures of such energies, always with at least one nondegenerate term, and one scalar calibration Q/c, c>0.

**Result.** The infimum, over these designs and calibrations, of the maximum relative error over functions with positive nonlinear energy tends to 1/17. Two designs attain this same limit. One fixes both sizes at the feasible integer nearest to 2t/3. The other takes k matched pairs and independently assigns each to direction A or B with probability u = min(1/2,2h/(3d)) each, freezing the rest. On the half slice this is simply three equiprobable labels. This result says nothing about signed combinations or more vertices.

**Argument.** The common degree decomposition of the Johnson operators follows from [Filmus, Lemma 4.3](https://arxiv.org/pdf/1406.0142). Evaluating on a product of disjoint indicator differences gives the signed split-pair formula in the enabling specification. With μ_j(r) denoting that eigenvalue, the four-corner response on degree j is

    λ_j(a,b) = 4 [1 − μ_j(a) − μ_j(b) + μ_j(a+b)].

For a mixture, average λ over sizes. The extrema L,H over j≥2 are sharp by pure-degree functions. The best rescaling uses c=(L+H)/2 and has distortion (H−L)/(H+L). Null terms a b = 0 vanish and can be deleted before normalizing mixture weights to sum to one.

First obtain a lower bound valid even for mixtures varying with d. Each positive-distance operator has zero diagonal, so the trace per dimension of the contrast operator is 4. Hence H≥4. At each fixed j, uniformly over r, sampling the j designated positions from each side without replacement differs from independent sampling by at most a constant times j²(1/k+1/h) in the expectation of a bounded product. Couple the draws until the first repeated position on either side. Consequently

    μ_j(r) = (1−r/t)^j + O_j(1/k+1/h).

At j=3 put x=a/t and y=b/t. Then λ_3=12xy(2−x−y)+o(1) uniformly. The three nonnegative factors x,y,2−x−y sum to two. The arithmetic and geometric mean inequality gives L≤E λ_3≤32/9+o(1). Together these two bounds force limiting inferior distortion at least (4−32/9)/(4+32/9)=1/17.

For either design a/t,b/t tend in probability to 2/3 by rounding or the law of large numbers. Therefore the limiting degree-j multiplier is

    4 [1 − 2(1/3)^j + (−1/3)^j].

For j≥2 its minimum is 32/9 at 2 and 3, and its supremum is 4. Passing from fixed degrees to all degrees requires a tail argument. For any fixed J and j≥J, the absolute signed expectation defining μ_j is bounded by the probability that the first J designated pairs all remain split. Conditional on a distance r with r/t tending to z, this probability tends, by the same coupling, to

    [(1−z(1−p))(1−zp) + z²p(1−p)]^J.

Here z is 2/3 or 4/3, and the bracket equals 1−z+2z²p(1−p), which is at most 5/9 at either specified z throughout the stated range. The same limit holds after averaging bounded probabilities over random distances. Taking the large-d limit first and then J large bounds all high-degree multipliers uniformly near 4. This proves attainment, including at p=1/4. In particular, the equal-third random control at p=1/2 has the same leading worst-case distortion as the optimized deterministic experiment. Finite values differ.

## Independent finite check

For k≥3 write μ_3(r)=1−A r+V r²−W r³. Expanding the product of the three differences, each of the form 1 minus the two flip indicators, gives the coefficients below. Let (n)_j denote a falling factorial.

    U = 1/(k)_2 + 2/(kh) + 1/(h)_2
    P = 1/(k)_3 + 1/(h)_3
    T = 1/[(k)_2 h] + 1/[k (h)_2]
    V = 3(U+P+T),  W = P+3T,  z = 2V/(3W).
    λ_3 = 12 W a b (z−a−b) ≤ 12 W (z/3)^3.

Nonnegativity of a squared contrast gives z≥a+b for positive a,b. The upper bound and H≥4 yield a finite lower bound on distortion. The script scripts/check_limit.py verified the identity and inequality using exact fractions on all 87,235 feasible positive ordered size pairs across all k≥3, k≤d/2, d≤64. It then compared full nonlinear spectra for 18 larger slices. See reports/limit.log. At (128,64) the lower bound, best equal-swap and random-thirds distortions are 4.697%, 5.007% and 7.063%. At (1024,512) they are 5.736%, 5.737% and 6.029%.

## The rate comparison needs two qualifications

For an unbiased replicate product estimating Q, a bounded block variance gives a mean-square precision cost proportional to the inverse squared tolerance. Calibrating Q by one number leaves deterministic bias. A comparison with the arbitrary-precision residual guarantee of [Saunshi et al., §3.2](https://arxiv.org/pdf/2210.01072) would require controlling that bias as the tolerance vanishes.

The proposed separation proof on a purely linear plus quadratic family also fails. On the product domain a quadratic stability polynomial is recovered at any three distinct fixed nodes, so there is no need for node spacing to shrink. On the slice the degree-specific stability basis is triangular in distance with nonzero leading coefficients through degree two. Three distinct distances suffice to invert that basis exactly. For k/d bounded away from zero and fixed distinct limiting normalized distances the inverse is bounded, since the limiting matrix is Vandermonde. With uniformly bounded fourth moments, the resulting estimate has variance at most of order inverse sample size, though its constant can depend on the additive component. This rules out the proposed universal inverse-cubic lower bound for that subfamily. It leaves a real advantage of the contrast over many covariance estimators when the additive signal is large.

For an explicit sequence take d=2k, the unit-normalized difference of indicators 1 and 2 times a fixed arbitrarily large C, plus √ε times the unit-normalized product of the differences for pairs (3,4) and (5,6). Add independent centered noise with a fixed fourth-moment bound. All pair-product normalization factors remain bounded for k≥3. At distances 0, floor(k/2), k observe products of independent retrainings, including two independent ones at distance zero. Each endpoint is uniform. By Cauchy–Schwarz the product second moments are bounded by a constant depending on C and the noise law. Interpolating three sample means from n independent pairs per node recovers W₂ without bias and with variance at most K(C)/n. Even an unknown intercept can be removed using sample covariances. Testing at threshold ε/2 costs O_C(ε⁻²) for fixed error probabilities by Chebyshev's inequality. This argument uses a quadratic promise and fixed nodes. It makes no claim about an estimator constrained to use shrinking nodes in the presence of unknown higher orders.
