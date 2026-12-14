# Scorecard of R3

Rule: R3.npz (linear, sha256 98e4e5c8dc36d50c); comparators: records of the article, solved with the three starts of the study.
Starts of the rule's own solves (default solve, rule, replacement, permutations): deployable starts: the zero start, then continuation in the log multipliers from the default pair (1, 1) started from zero; no solve uses the exact solution.
Score: INCOMPLETE (4 failed cases of 42).

Ratios are paired geometric means of A/B errors over the cases where the rule converged and both A and B converged (n pairs); wins are joint wins A/B and B/A: strict (both errors lower, divergence ratio <= 1.2) and with a 5% margin. Permutation rows pair each of the five permutations with the case (5 pairs per case). Cavity: exact composite error integrals; the per-case pair is the one fitted against the same reference. A scope with failed cases is incomplete: its ratios cover only the cases where the rule converged.

'beats X' = paired geometric means of e_u and e_p over X both below 1 - 1e-9; 'gain is placement' only if the rule beats the family pair, its own geometric-mean replacement and its own permutations (all five per case pooled). Joint wins follow the article (strict inequalities): on a field that is uniform up to rounding they count rounding differences.

## i: 24 cases

| A vs B | n | e_u | e_p | d | wins strict | wins 5% |
|---|---|---|---|---|---|---|
| rule vs SH | 24 | 0.685 | 0.282 | 1.007 | 24/0 | 24/0 |
| rule vs coth | 24 | 1.090 | 0.693 | 1.008 | 2/0 | 2/0 |
| rule vs family_pair | 24 | 1.097 | 0.756 | 1.005 | 0/0 | 0/0 |
| rule vs percase_pair | 24 | 1.110 | 0.776 | 1.004 | 1/0 | 0/0 |
| replacement vs SH | 24 | 0.666 | 0.387 | 1.004 | 24/0 | 24/0 |
| replacement vs coth | 24 | 1.059 | 0.950 | 1.004 | 4/9 | 1/4 |
| replacement vs family_pair | 24 | 1.066 | 1.036 | 1.002 | 0/16 | 0/3 |
| replacement vs percase_pair | 24 | 1.079 | 1.063 | 1.001 | 0/14 | 0/2 |
| permutations vs family_pair | 120 | 1.102 | 1.447 | 1.029 | 0/115 | 0/49 |
| permutations vs SH | 120 | 0.688 | 0.540 | 1.031 | 120/0 | 120/0 |
| rule vs replacement | 24 | 1.029 | 0.730 | 1.003 | 8/0 | 1/0 |
| rule vs permutations | 120 | 0.995 | 0.522 | 0.976 | 68/0 | 25/0 |

Cases: 24; the rule converged in 24 and failed (or was not applied) in 0.
Solves of the rule, replacement and permutations: 168; failed 0; converged only from a fallback start 1 (a start other than zero: continuation, or with --study-starts also the interpolant of the exact solution or reference). Failed arms: none.
Comparators that converged only from the interpolant of the exact solution or reference: SH 0, coth 0, family_pair 0, percase_pair 0; only from continuation (whose first solve may itself have started from the interpolant): SH 0, coth 0, family_pair 0, percase_pair 0 (of 24 cases).

Reading: no gain over the family pair; placement does not help.

## ii: 12 cases, INCOMPLETE: the rule failed in 3

| A vs B | n | e_u | e_p | d | wins strict | wins 5% |
|---|---|---|---|---|---|---|
| rule vs SH | 9 | 0.755 | 0.254 | 1.041 | 8/1 | 7/1 |
| rule vs coth | 9 | 1.086 | 0.881 | 1.060 | 0/3 | 0/1 |
| rule vs family_pair | 9 | 1.057 | 0.777 | 1.056 | 1/2 | 0/1 |
| rule vs percase_pair | 9 | 1.091 | 0.940 | 1.061 | 0/3 | 0/2 |
| replacement vs SH | 9 | 0.755 | 0.394 | 1.007 | 7/2 | 7/1 |
| replacement vs coth | 9 | 1.087 | 1.367 | 1.025 | 0/8 | 0/5 |
| replacement vs family_pair | 9 | 1.058 | 1.207 | 1.021 | 0/9 | 0/3 |
| replacement vs percase_pair | 9 | 1.092 | 1.460 | 1.026 | 0/9 | 0/4 |
| permutations vs family_pair | 45 | 1.080 | 1.665 | 1.075 | 1/43 | 1/13 |
| permutations vs SH | 45 | 0.771 | 0.543 | 1.059 | 32/9 | 32/7 |
| rule vs replacement | 9 | 0.999 | 0.644 | 1.034 | 5/1 | 1/0 |
| rule vs permutations | 45 | 0.979 | 0.467 | 0.982 | 38/4 | 8/4 |

Cases: 12; the rule converged in 9 and failed (or was not applied) in 3.
Solves of the rule, replacement and permutations: 84; failed 21; converged only from a fallback start 12 (a start other than zero: continuation, or with --study-starts also the interpolant of the exact solution or reference). Failed arms: rule 3, rule/gm 3, rule/perm0 3, rule/perm1 3, rule/perm2 3, rule/perm3 3, rule/perm4 3.
Comparators that converged only from the interpolant of the exact solution or reference: SH 3, coth 3, family_pair 2, percase_pair 1; only from continuation (whose first solve may itself have started from the interpolant): SH 0, coth 0, family_pair 0, percase_pair 0 (of 12 cases).

Reading: incomplete (3 of 12 cases failed); no gain over the family pair; the field's placement beats its replacement and permutations.

## all 2D: 36 cases, INCOMPLETE: the rule failed in 3

| A vs B | n | e_u | e_p | d | wins strict | wins 5% |
|---|---|---|---|---|---|---|
| rule vs SH | 33 | 0.703 | 0.274 | 1.016 | 32/1 | 31/1 |
| rule vs coth | 33 | 1.089 | 0.740 | 1.022 | 2/3 | 2/1 |
| rule vs family_pair | 33 | 1.086 | 0.762 | 1.019 | 1/2 | 0/1 |
| rule vs percase_pair | 33 | 1.105 | 0.817 | 1.019 | 1/3 | 0/2 |
| replacement vs SH | 33 | 0.689 | 0.389 | 1.004 | 31/2 | 31/1 |
| replacement vs coth | 33 | 1.067 | 1.049 | 1.010 | 4/17 | 1/9 |
| replacement vs family_pair | 33 | 1.064 | 1.080 | 1.007 | 0/25 | 0/6 |
| replacement vs percase_pair | 33 | 1.083 | 1.159 | 1.008 | 0/23 | 0/6 |
| permutations vs family_pair | 165 | 1.096 | 1.504 | 1.041 | 1/158 | 1/62 |
| permutations vs SH | 165 | 0.710 | 0.541 | 1.039 | 152/9 | 152/7 |
| rule vs replacement | 33 | 1.021 | 0.705 | 1.011 | 13/1 | 2/0 |
| rule vs permutations | 165 | 0.991 | 0.507 | 0.978 | 106/4 | 33/4 |

Cases: 36; the rule converged in 33 and failed (or was not applied) in 3.
Solves of the rule, replacement and permutations: 252; failed 21; converged only from a fallback start 13 (a start other than zero: continuation, or with --study-starts also the interpolant of the exact solution or reference). Failed arms: rule 3, rule/gm 3, rule/perm0 3, rule/perm1 3, rule/perm2 3, rule/perm3 3, rule/perm4 3.
Comparators that converged only from the interpolant of the exact solution or reference: SH 3, coth 3, family_pair 2, percase_pair 1; only from continuation (whose first solve may itself have started from the interpolant): SH 0, coth 0, family_pair 0, percase_pair 0 (of 36 cases).

Reading: incomplete (3 of 36 cases failed); no gain over the family pair; placement does not help.

## cavity (coth ref.): 6 cases, INCOMPLETE: the rule failed in 1

| A vs B | n | e_u | e_p | d | wins strict | wins 5% |
|---|---|---|---|---|---|---|
| rule vs SH | 5 | 0.931 | 0.625 | 1.062 | 3/1 | 3/1 |
| rule vs coth | 5 | 1.366 | 1.595 | 1.067 | 0/5 | 0/4 |
| rule vs family_pair | 5 | 1.391 | 1.521 | 1.028 | 0/5 | 0/5 |
| rule vs percase_pair | 5 | 1.487 | 1.879 | 1.033 | 0/5 | 0/5 |
| replacement vs SH | 5 | 0.797 | 0.495 | 1.039 | 5/0 | 5/0 |
| replacement vs coth | 5 | 1.168 | 1.262 | 1.043 | 0/4 | 0/3 |
| replacement vs family_pair | 5 | 1.190 | 1.204 | 1.005 | 0/4 | 0/3 |
| replacement vs percase_pair | 5 | 1.272 | 1.487 | 1.010 | 0/5 | 0/5 |
| permutations vs family_pair | 25 | 1.232 | 1.366 | 1.067 | 0/20 | 0/18 |
| permutations vs SH | 25 | 0.825 | 0.562 | 1.103 | 16/2 | 13/0 |
| rule vs replacement | 5 | 1.169 | 1.263 | 1.023 | 0/5 | 0/4 |
| rule vs permutations | 25 | 1.129 | 1.114 | 0.963 | 3/20 | 3/17 |

Cases: 6; the rule converged in 5 and failed (or was not applied) in 1.
Solves of the rule, replacement and permutations: 42; failed 7; converged only from a fallback start 0 (a start other than zero: continuation, or with --study-starts also the interpolant of the exact solution or reference). Failed arms: rule 1, rule/gm 1, rule/perm0 1, rule/perm1 1, rule/perm2 1, rule/perm3 1, rule/perm4 1.
Comparators that converged only from the interpolant of the exact solution or reference: SH 1, coth 1, family_pair 1, percase_pair 1; only from continuation (whose first solve may itself have started from the interpolant): SH 0, coth 0, family_pair 0, percase_pair 0 (of 6 cases).

Reading: incomplete (1 of 6 cases failed); no gain over the family pair; placement does not help.

## cavity (ST ref.): 6 cases, INCOMPLETE: the rule failed in 1

| A vs B | n | e_u | e_p | d | wins strict | wins 5% |
|---|---|---|---|---|---|---|
| rule vs SH | 5 | 0.931 | 0.625 | 1.062 | 3/1 | 3/1 |
| rule vs coth | 5 | 1.366 | 1.595 | 1.067 | 0/5 | 0/4 |
| rule vs family_pair | 5 | 1.391 | 1.521 | 1.028 | 0/5 | 0/5 |
| rule vs percase_pair | 5 | 1.487 | 1.878 | 1.033 | 0/5 | 0/5 |
| replacement vs SH | 5 | 0.797 | 0.495 | 1.039 | 5/0 | 5/0 |
| replacement vs coth | 5 | 1.168 | 1.263 | 1.043 | 0/4 | 0/3 |
| replacement vs family_pair | 5 | 1.190 | 1.204 | 1.005 | 0/4 | 0/3 |
| replacement vs percase_pair | 5 | 1.272 | 1.487 | 1.010 | 0/5 | 0/5 |
| permutations vs family_pair | 25 | 1.232 | 1.366 | 1.067 | 0/20 | 0/18 |
| permutations vs SH | 25 | 0.825 | 0.562 | 1.103 | 16/2 | 13/0 |
| rule vs replacement | 5 | 1.169 | 1.263 | 1.023 | 0/5 | 0/4 |
| rule vs permutations | 25 | 1.129 | 1.114 | 0.963 | 3/20 | 3/17 |

Cases: 6; the rule converged in 5 and failed (or was not applied) in 1.
Solves of the rule, replacement and permutations: 42; failed 7; converged only from a fallback start 0 (a start other than zero: continuation, or with --study-starts also the interpolant of the exact solution or reference). Failed arms: rule 1, rule/gm 1, rule/perm0 1, rule/perm1 1, rule/perm2 1, rule/perm3 1, rule/perm4 1.
Comparators that converged only from the interpolant of the exact solution or reference: SH 1, coth 1, family_pair 1, percase_pair 1; only from continuation (whose first solve may itself have started from the interpolant): SH 0, coth 0, family_pair 0, percase_pair 0 (of 6 cases).

Reading: incomplete (1 of 6 cases failed); no gain over the family pair; placement does not help.

Default solve repeated: largest relative difference to the stored record 0.0e+00 (cases where both converged); failed in 4 cases. Time of the default solve (belongs to the rule) 13.4 s in total, rule evaluation 0.05 s, all cases 152.7 s (wall-clock time on this machine; the scorecard does not compute the time to equal accuracy).

