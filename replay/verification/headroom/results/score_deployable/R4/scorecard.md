# Scorecard of R4_s0

Rule: R4_s0.npz (net, sha256 a95003d2219142ba); comparators: records of the article, solved with the three starts of the study.
Starts of the rule's own solves (default solve, rule, replacement, permutations): deployable starts: the zero start, then continuation in the log multipliers from the default pair (1, 1) started from zero; no solve uses the exact solution.
Score: INCOMPLETE (4 failed cases of 42).

Ratios are paired geometric means of A/B errors over the cases where the rule converged and both A and B converged (n pairs); wins are joint wins A/B and B/A: strict (both errors lower, divergence ratio <= 1.2) and with a 5% margin. Permutation rows pair each of the five permutations with the case (5 pairs per case). Cavity: exact composite error integrals; the per-case pair is the one fitted against the same reference. A scope with failed cases is incomplete: its ratios cover only the cases where the rule converged.

'beats X' = paired geometric means of e_u and e_p over X both below 1 - 1e-9; 'gain is placement' only if the rule beats the family pair, its own geometric-mean replacement and its own permutations (all five per case pooled). Joint wins follow the article (strict inequalities): on a field that is uniform up to rounding they count rounding differences.

## i: 24 cases

| A vs B | n | e_u | e_p | d | wins strict | wins 5% |
|---|---|---|---|---|---|---|
| rule vs SH | 24 | 0.646 | 0.243 | 1.011 | 24/0 | 24/0 |
| rule vs coth | 24 | 1.029 | 0.596 | 1.012 | 4/0 | 4/0 |
| rule vs family_pair | 24 | 1.036 | 0.650 | 1.009 | 4/0 | 3/0 |
| rule vs percase_pair | 24 | 1.048 | 0.667 | 1.009 | 4/0 | 2/0 |
| replacement vs SH | 24 | 0.637 | 0.372 | 1.002 | 24/0 | 24/0 |
| replacement vs coth | 24 | 1.014 | 0.914 | 1.003 | 4/7 | 3/2 |
| replacement vs family_pair | 24 | 1.020 | 0.998 | 1.001 | 1/12 | 0/0 |
| replacement vs percase_pair | 24 | 1.033 | 1.023 | 1.000 | 0/8 | 0/0 |
| permutations vs family_pair | 120 | 1.063 | 1.531 | 1.031 | 1/116 | 0/54 |
| permutations vs SH | 120 | 0.664 | 0.571 | 1.032 | 120/0 | 119/0 |
| rule vs replacement | 24 | 1.015 | 0.652 | 1.009 | 5/0 | 3/0 |
| rule vs permutations | 120 | 0.974 | 0.424 | 0.979 | 61/0 | 24/0 |

Cases: 24; the rule converged in 24 and failed (or was not applied) in 0.
Solves of the rule, replacement and permutations: 168; failed 0; converged only from a fallback start 0 (a start other than zero: continuation, or with --study-starts also the interpolant of the exact solution or reference). Failed arms: none.
Comparators that converged only from the interpolant of the exact solution or reference: SH 0, coth 0, family_pair 0, percase_pair 0; only from continuation (whose first solve may itself have started from the interpolant): SH 0, coth 0, family_pair 0, percase_pair 0 (of 24 cases).

Reading: no gain over the family pair; placement does not help.

## ii: 12 cases, INCOMPLETE: the rule failed in 3

| A vs B | n | e_u | e_p | d | wins strict | wins 5% |
|---|---|---|---|---|---|---|
| rule vs SH | 9 | 0.696 | 0.180 | 1.023 | 8/0 | 8/0 |
| rule vs coth | 9 | 1.001 | 0.625 | 1.042 | 0/0 | 0/0 |
| rule vs family_pair | 9 | 0.974 | 0.552 | 1.038 | 2/0 | 0/0 |
| rule vs percase_pair | 9 | 1.005 | 0.667 | 1.043 | 0/0 | 0/0 |
| replacement vs SH | 9 | 0.728 | 0.343 | 0.988 | 7/1 | 7/0 |
| replacement vs coth | 9 | 1.047 | 1.191 | 1.006 | 0/7 | 0/1 |
| replacement vs family_pair | 9 | 1.019 | 1.052 | 1.002 | 2/7 | 0/1 |
| replacement vs percase_pair | 9 | 1.052 | 1.272 | 1.007 | 0/9 | 0/1 |
| permutations vs family_pair | 45 | 1.037 | 1.809 | 1.075 | 0/40 | 0/11 |
| permutations vs SH | 45 | 0.740 | 0.590 | 1.060 | 37/7 | 36/6 |
| rule vs replacement | 9 | 0.956 | 0.524 | 1.036 | 4/0 | 1/0 |
| rule vs permutations | 45 | 0.939 | 0.305 | 0.965 | 38/1 | 11/1 |

Cases: 12; the rule converged in 9 and failed (or was not applied) in 3.
Solves of the rule, replacement and permutations: 84; failed 21; converged only from a fallback start 16 (a start other than zero: continuation, or with --study-starts also the interpolant of the exact solution or reference). Failed arms: rule 3, rule/gm 3, rule/perm0 3, rule/perm1 3, rule/perm2 3, rule/perm3 3, rule/perm4 3.
Comparators that converged only from the interpolant of the exact solution or reference: SH 3, coth 3, family_pair 2, percase_pair 1; only from continuation (whose first solve may itself have started from the interpolant): SH 0, coth 0, family_pair 0, percase_pair 0 (of 12 cases).

Reading: incomplete (3 of 12 cases failed); gain over the family pair; gain is placement.

## all 2D: 36 cases, INCOMPLETE: the rule failed in 3

| A vs B | n | e_u | e_p | d | wins strict | wins 5% |
|---|---|---|---|---|---|---|
| rule vs SH | 33 | 0.659 | 0.224 | 1.014 | 32/0 | 32/0 |
| rule vs coth | 33 | 1.021 | 0.603 | 1.020 | 4/0 | 4/0 |
| rule vs family_pair | 33 | 1.018 | 0.622 | 1.017 | 6/0 | 3/0 |
| rule vs percase_pair | 33 | 1.036 | 0.667 | 1.018 | 4/0 | 2/0 |
| replacement vs SH | 33 | 0.660 | 0.364 | 0.998 | 31/1 | 31/0 |
| replacement vs coth | 33 | 1.023 | 0.982 | 1.004 | 4/14 | 3/3 |
| replacement vs family_pair | 33 | 1.020 | 1.012 | 1.001 | 3/19 | 0/1 |
| replacement vs percase_pair | 33 | 1.038 | 1.086 | 1.002 | 0/17 | 0/1 |
| permutations vs family_pair | 165 | 1.056 | 1.602 | 1.043 | 1/156 | 0/65 |
| permutations vs SH | 165 | 0.684 | 0.576 | 1.040 | 157/7 | 155/6 |
| rule vs replacement | 33 | 0.998 | 0.614 | 1.016 | 9/0 | 4/0 |
| rule vs permutations | 165 | 0.965 | 0.388 | 0.976 | 99/1 | 35/1 |

Cases: 36; the rule converged in 33 and failed (or was not applied) in 3.
Solves of the rule, replacement and permutations: 252; failed 21; converged only from a fallback start 16 (a start other than zero: continuation, or with --study-starts also the interpolant of the exact solution or reference). Failed arms: rule 3, rule/gm 3, rule/perm0 3, rule/perm1 3, rule/perm2 3, rule/perm3 3, rule/perm4 3.
Comparators that converged only from the interpolant of the exact solution or reference: SH 3, coth 3, family_pair 2, percase_pair 1; only from continuation (whose first solve may itself have started from the interpolant): SH 0, coth 0, family_pair 0, percase_pair 0 (of 36 cases).

Reading: incomplete (3 of 36 cases failed); no gain over the family pair; the field's placement beats its replacement and permutations.

## cavity (coth ref.): 6 cases, INCOMPLETE: the rule failed in 1

| A vs B | n | e_u | e_p | d | wins strict | wins 5% |
|---|---|---|---|---|---|---|
| rule vs SH | 5 | 0.881 | 0.599 | 1.128 | 3/0 | 3/0 |
| rule vs coth | 5 | 1.291 | 1.529 | 1.133 | 0/4 | 0/4 |
| rule vs family_pair | 5 | 1.315 | 1.458 | 1.092 | 0/4 | 0/3 |
| rule vs percase_pair | 5 | 1.406 | 1.801 | 1.097 | 0/5 | 0/5 |
| replacement vs SH | 5 | 0.737 | 0.525 | 1.044 | 5/0 | 5/0 |
| replacement vs coth | 5 | 1.081 | 1.339 | 1.048 | 0/3 | 0/3 |
| replacement vs family_pair | 5 | 1.100 | 1.277 | 1.010 | 0/5 | 0/2 |
| replacement vs percase_pair | 5 | 1.177 | 1.577 | 1.014 | 0/4 | 0/3 |
| permutations vs family_pair | 25 | 1.126 | 1.458 | 1.093 | 2/21 | 0/11 |
| permutations vs SH | 25 | 0.754 | 0.599 | 1.129 | 15/0 | 14/0 |
| rule vs replacement | 5 | 1.195 | 1.142 | 1.081 | 0/3 | 0/3 |
| rule vs permutations | 25 | 1.168 | 1.000 | 0.999 | 7/12 | 1/10 |

Cases: 6; the rule converged in 5 and failed (or was not applied) in 1.
Solves of the rule, replacement and permutations: 42; failed 7; converged only from a fallback start 0 (a start other than zero: continuation, or with --study-starts also the interpolant of the exact solution or reference). Failed arms: rule 1, rule/gm 1, rule/perm0 1, rule/perm1 1, rule/perm2 1, rule/perm3 1, rule/perm4 1.
Comparators that converged only from the interpolant of the exact solution or reference: SH 1, coth 1, family_pair 1, percase_pair 1; only from continuation (whose first solve may itself have started from the interpolant): SH 0, coth 0, family_pair 0, percase_pair 0 (of 6 cases).

Reading: incomplete (1 of 6 cases failed); no gain over the family pair; placement does not help.

## cavity (ST ref.): 6 cases, INCOMPLETE: the rule failed in 1

| A vs B | n | e_u | e_p | d | wins strict | wins 5% |
|---|---|---|---|---|---|---|
| rule vs SH | 5 | 0.881 | 0.600 | 1.128 | 3/0 | 3/0 |
| rule vs coth | 5 | 1.291 | 1.529 | 1.133 | 0/4 | 0/4 |
| rule vs family_pair | 5 | 1.315 | 1.458 | 1.092 | 0/4 | 0/3 |
| rule vs percase_pair | 5 | 1.406 | 1.801 | 1.097 | 0/5 | 0/5 |
| replacement vs SH | 5 | 0.737 | 0.525 | 1.044 | 5/0 | 5/0 |
| replacement vs coth | 5 | 1.081 | 1.339 | 1.048 | 0/3 | 0/3 |
| replacement vs family_pair | 5 | 1.101 | 1.277 | 1.010 | 0/5 | 0/2 |
| replacement vs percase_pair | 5 | 1.177 | 1.577 | 1.014 | 0/4 | 0/3 |
| permutations vs family_pair | 25 | 1.126 | 1.458 | 1.093 | 2/21 | 0/11 |
| permutations vs SH | 25 | 0.754 | 0.599 | 1.129 | 15/0 | 14/0 |
| rule vs replacement | 5 | 1.195 | 1.142 | 1.081 | 0/3 | 0/3 |
| rule vs permutations | 25 | 1.168 | 1.000 | 0.999 | 7/12 | 1/10 |

Cases: 6; the rule converged in 5 and failed (or was not applied) in 1.
Solves of the rule, replacement and permutations: 42; failed 7; converged only from a fallback start 0 (a start other than zero: continuation, or with --study-starts also the interpolant of the exact solution or reference). Failed arms: rule 1, rule/gm 1, rule/perm0 1, rule/perm1 1, rule/perm2 1, rule/perm3 1, rule/perm4 1.
Comparators that converged only from the interpolant of the exact solution or reference: SH 1, coth 1, family_pair 1, percase_pair 1; only from continuation (whose first solve may itself have started from the interpolant): SH 0, coth 0, family_pair 0, percase_pair 0 (of 6 cases).

Reading: incomplete (1 of 6 cases failed); no gain over the family pair; placement does not help.

Default solve repeated: largest relative difference to the stored record 0.0e+00 (cases where both converged); failed in 4 cases. Time of the default solve (belongs to the rule) 14.6 s in total, rule evaluation 0.07 s, all cases 184.2 s (wall-clock time on this machine; the scorecard does not compute the time to equal accuracy).

