# Follow-up checks | 12 December 2026

These are post hoc. The primary roster and fields are frozen. Seeing the
selected value on the lower boundary and some small strict gains motivated
all three diagnostics. No additional learned fitting or test selection.

1. Refit a *uniform pair only* on the four validation cases using the same
   averaged F, its two summed discrete-adjoint derivatives and log-space
   L-BFGS-B on [1/128,4]². Start at the grid winner and at the fitted
   training log means. Report both traces and the lower complete minimum.
   This offers an off-grid comparator without a global optimality claim.
2. Repeat the 12 cases at 6 points per direction for assembly and 10
   for integration, 1e-13 tolerance. Check all decisions in both directions
   against all controls with every SH-dependent field recomputed. Include
   the additional uniform fit at both primary and higher quadrature.
3. Double each spatial resolution with the primary integration and
   tolerance. Evaluate all eight arms on those 12 meshes (96 slots),
   keeping flow identities, seeds, fit and tuned control values fixed.
   Report each separately from primary counts. These are repeated flows,
   neither new independent samples nor a test of high Reynolds numbers.
