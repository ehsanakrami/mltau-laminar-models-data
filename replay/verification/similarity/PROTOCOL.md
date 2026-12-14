# Similarity under velocity and length changes

Follow-up to S40. Freeze before computing any new flow outcomes. The
question is whether the published pressure ridge changes the normalized
solution for dynamically similar problems and whether removing dimensional
features is sufficient to preserve accuracy. This is a separate independent
steady Q1 implementation. Do not pool it with native accuracy or timing rows.

* Use the sinusoidal velocity in verification/oseen_q1_factorial.py and
  pressure sin(k pi x) sin(k pi y). Set k = 1.25, 2.75, viscosity = 0.032,
  0.064, grids 12 by 8 and 8 by 12, and scale pairs (U,L) = (1,1),
  (2,1), (1,2). On the scaled square transform velocity, pressure,
  viscosity and force by U, U², UL and U²/L respectively. Zero wall data.
* Compare SH, its fitted constant, the released 24-input ridge, a spatially
  uniform per-predictor geometric mean of that ridge, and one 10-input
  refit using only zero-based columns 1,2,3,4,12,13,14,15,16,20.
  Freeze all weights across scales. Fit only the 45 qualified teachers
  with equal family, within-family case and within-case cell weights.
  Use the released asinh, standardization, clipping and penalty 0.001.
  Recover the full ridge first. No outcome-based model selection.
* Assemble the symmetric weak stress, advective convection, vector residual
  and pointwise stationary SH parameters. Solve the nonlinear free equations
  from zero. Require a scaled free residual below 1e-10. Preserve failures
  among all 120 arm positions. Check a pilot and a higher quadrature
  comparison. Recompute mean-free pressure, velocity and divergence errors
  in base units by separate quadrature. Check scale drift of SH, constant
  and reduced ridge below 1e-7 relative in each norm.
* Report geometric means of paired normalized errors against the same
  fitted constant, plus changes with scale and variation versus the
  casewise constant. Repeated scales are dependent. Report all arm rows
  and joint passes (strictly lower velocity and pressure than SH with
  divergence no greater than 1.2 times SH). No cost or population inference.
