# Centered spatial placement | 12 December 2026

This additional experiment was motivated by the sensitivity to continuous
calibration and mesh refinement in the initial results. Freeze a single
S45-style transformation before new solves. Fit nothing. Both S and P
have now been seen. The new parameter tuples were absent from training,
validation and the initial twelve test positions.

Use family S then P, (m,k,nu)=(.9,1.375,.045) then (1.4,2.125,.055),
(5,5,5), (8,4,4), (4,4,8), fastest index last. Repeat all positions
on doubled grids. Use 4 and 8 points per direction and residual tolerance
1e-11. Use 6 and 10 points and tolerance 1e-13 on the twelve base
positions as a quadrature check. Start all arms from zero. Keep all failures.

Arms are SH, the uniform local validation minimum from the two fixed
optimization starts, the original learned rule, the centered field, and
its fixed PCG64 paired permutation (seed 98300 + index 0..11, same seed
on doubled grids). Use the same SH-derived features, fit and clipping.
Keep the optimized continuity multiplier at its lower bound 1/128 and
the geometric mean of the momentum multipliers at the unrounded optimized
value c*. Take the centered deviations d of clipped momentum log predictions
from their volume-weighted mean. All cells have equal volume. Use
b=min(1,log(4/c*)/max(d),log(c* 128)/max(-d)), omitting zero denominators.
Set cM=c* exp(b d), with no pointwise re-clipping, no amplitude search and
zero amplitude as a checksum against the uniform comparator. Verify the
bounds, mean, null field and permutation identity. Spatial assignment is
the only difference from permutation. The predictor cost remains additional.

Report the two-sided strict and 5% joint endpoints with divergence capped
at 1.2 in the direction scored, paired geometric means by family and ladder,
and per-position ratios for the centered rule against all four comparators.
The primary comparison here is against the continuously calibrated uniform
pair. This is a follow-up on familiar constructions, with no reinterpretation
of the first test or its adverse results.
