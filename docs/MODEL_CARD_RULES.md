# Model card: rules of the open study

Rules map local diagnostics of a default solution to two multipliers per cell, `c_M` for the SUPG/PSPG parameter
and `c_C` for the grad-div parameter of the default law (called SH in the manuscript), on steady incompressible
flow with Q1/Q1 elements on Cartesian meshes. They were built to measure what spatial placement of a
stabilization parameter adds beyond a calibrated constant, not as methods to deploy.

## Files

All under `replay/verification/headroom/results/x4/`.

| File | Rule | Form | Training |
|---|---|---|---|
| `2d/models/family_pair.npz` | calibrated pair | two constants | mean objective over the 216 training cases, through the solver |
| `2d/models/R1.npz` | R1 | ridge regression on the 22 diagnostics | per-cell fields optimized with the adjoint on each training case (penalty 0.01) |
| `2d/models/R2.npz` | R2 | as R1 | the same fields with a neighbour penalty |
| `2d/models/R3.npz` | R3 | affine map of the 22 standardized diagnostics | through the solver (discrete adjoint), converged in 160 iterations |
| `2d/models/R3_half.npz`, `R3_quarter.npz` | R3 on half and a quarter of the training flows | as R3 | learning-curve variants |
| `2d/models/R4_s0.npz` | **R4** (selected seed) | 22-16-16-2 tanh network | through the solver; stopped at its limit of 500 iterations |
| `2d/models/R4_s1.npz`, `R4_s2.npz` | R4, the two other seeds | as R4 | kept for completeness; selection was on 16 validation cases |
| `3d/models/R3p.npz`, `3d/models/family_pair.npz` | R3' and its pair | affine | 12 three-dimensional training cases |
| `../../../brick3d/results/model.json` | R1' | ridge | earlier three-dimensional study |

Arrays: `mean`, `scale` (standardization of the inputs, fitted on the training cells); `intercept`, `coef`
(ridge); `theta` (affine, intercept in row 0); `x` (network parameters, flattened; layout in `rules.py`);
`trace` (objective history of the fit). `fit.jsonl` next to the models records every fit with its iterations,
termination message and wall time. Loading and evaluation: `load_rules` and `field_of` in `run_x4.py`, or simply
`python score_rule.py results/x4/2d/models/R4_s0.npz`.

## Inputs and outputs

- Inputs: 22 dimensionless diagnostics of the default solution at each cell centre (`cell_features` and
  `diagnostics` in `study.py`), arcsinh-transformed: scaled velocity, velocity gradient, strain, rotation and
  divergence, pressure gradient, body force and strong residual, their alignments, directional cell Péclet
  measures, the cell aspect ratio and the distance to the nearest wall in cells.
- Outputs: log multipliers, clipped to the box [1/128, 4] in each channel.
- Objective of every fit through the solver: `F = log e_u + log e_p + 0.2 log e_div` (velocity, mean-free
  pressure and divergence errors against the manufactured solution), mean over the training cases.

## Training and test data

- Training: 216 cases, two manufactured families (S, P) at nine parameter pairs and four viscosities
  (0.08, 0.04, 0.02, 0.01) on square meshes with 12, 16 and 24 cells per side. Validation: 16 cases.
  `python score_rule.py --list-training` prints both rosters.
- Test: 40 cases on flows that no fit used: (i) four smooth flows and (ii) two wall-layer flows at two
  viscosities on 16, 32 and 48 cells per side; (iii) four cases on stretched cells; and a regularized lid-driven
  cavity on which nothing was fitted.

## What they do, and what they do not

Paired geometric means of the pressure error relative to the calibrated pair (records `2d/test.jsonl`):

| Rule | smooth flows (24 cases) | wall-layer flows (12) | stretched cells (4) |
|---|---|---|---|
| R1, R2 | 1.07, 1.05 | 1.06, 1.06 | 1.04, 1.03 |
| R3 | 0.756 | 0.805 | 9.92 |
| R4 | 0.650 | 0.529 | 4.28 |

- The gain of R3 and R4 is in pressure; their velocity error is within about ten percent of the pair's. A uniform
  pair fitted for pressure alone does not reach it (post hoc control, `2d/posthoc_pressure_pair.jsonl`).
- On stretched cells the rules as trained fail: one input is constant on the square training cells, its
  training scale sits on the lower clip of the standardization, and the outputs saturate. With that input held
  at its training value (post hoc control, `2d/posthoc_frozen_input.jsonl`) the rules are on a par with the pair.
  The rules were never trained on a stretched cell.
- In three dimensions R3' has 1.20 times the pressure error of its pair; on the cavity all four rules lose to the
  pair (1.20 to 1.67).
- Half of the wall-layer test cases needed a Newton start from the exact solution in at least one arm. With
  the deployable starts of `score_rule.py` the stored rules cannot be applied in 4 of the 42 test cases with at
  most 48 cells per side (`results/score_deployable/`).
- Time to equal accuracy: with the corrected solve started from zero, R4 needs 0.98 to 1.23 times the time of
  its comparators to reach their pressure error. Training is not charged in that figure.

## Intended use

Research: as reference points for new rules scored with `score_rule.py`, and for inspection of what was
learned. Not intended for production simulations, turbulent or transient flow, unstructured meshes or
higher-order elements; none of these was tested.
