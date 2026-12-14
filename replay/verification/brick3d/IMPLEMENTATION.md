# Pre-scoring addendum | 12 December 2026

Following review, include the model's lower bound on both axes. The
validation grid now has 36 pairs from {1/128,1/64,1/16,1/4,1,4}²,
144 solves. This supersedes 25 in PROTOCOL.md. Resolve exact ties by
ascending (cM,cC). No model selection over feature sets, penalties or
teacher iteration counts. Require all training cases to complete and
positive scores. A failed trial in descent is recorded and ineligible.
A missing SH predictor leaves the three model-dependent positions missing.
No imputation. Use common completions for ratios and all attempts for counts.

Order test positions as printed, family first, parameter tuple next, mesh
last (fastest). Enumerate cells in Cartesian order with z fastest. Index
0 and 11 are selected for higher-order (5,10) and tighter (1e-13)
comparisons of all seven arms with the same fit. Repeat error integration
at 10 on the original fields. Verification ladder uses n=4,6,8. Scale
free momentum and continuity residuals by U²L² and UL² respectively for
length scale L and speed U. If a channel has exactly zero gradient it
remains unchanged. Retain the converged root for trial warm starts.
Use e_u, e_p, d in base units. Subtracting the baseline F does not
affect gradients or pair selection. Require a strict decrease in F.

At cell centers let v=h u/nu, B=h² grad u/nu, b=h³ grad p/nu²,
f0=h³ f/nu², r=Bv+b-f0, l_i=h_i/h, and s_i the nearest face-of-domain
distance measured in cells along i. The force is available at deployment.
Use the following ordered columns, each transformed by asinh.

1. |v|, ||B||, ||sym B||, ||skew B||, tr B, |tr B|
2. |b|, |f0|, |r|, |Bv|, v.b, v.r, b.r
3. sum(v_i/l_i)², sum(v_i l_i)², max l_i / min l_i
4. min s_i, sum exp(-s_i), min(s_i l_i)
5. ||B||/(1+|v|), |r|/(1+|b|+|f0|), |tr B|/(1+||B||)

Vector norms are Euclidean and matrix norms are Frobenius. Center using
weighted training means and divide by weighted population standard deviations
floored at 1e-8, no feature clipping. Use cell weight 1/(12 N_case) in
standardization, intercept and mean-square loss. Clip both output log
channels to [log(1/128),log 4].
