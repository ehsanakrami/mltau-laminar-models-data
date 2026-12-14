# New three-dimensional experiment | 12 December 2026

This design is fixed before scoring any 3D flow. The SHA-256 digest and
history of this file identify the design. This is a new fit for the steady
operator. The archived 2D neural pilot is an independent computational test
and has no role in selecting this experiment.

## Questions

Does a spatial two-channel rule improve both velocity and pressure with
acceptable divergence against (i) unmodified SH and (ii) the best uniform
pair on separate validation problems? How much does placing the coefficients
matter once their means or their paired empirical distribution are fixed?

## Units and cases

Use x in the unit cube. Set u=curl A. For cyclic i=1,2,3 let
A_i=a_i W sin(m pi x_(i+1))/pi, a=(1,.7,.4). W is the product over
coordinates of sin²(pi x) for S, 16 x²(1-x)² for P. The pressure is
cos(k pi x) sin((k+.25) pi y) cos((k+.5) pi z) for S and
sin(k pi x) cos((k+.25) pi y) sin((k+.5) pi z) for P. Evaluate the steady
Navier–Stokes body force analytically. Impose zero velocity, pin one pressure
node and remove the mean difference for scoring. Inputs are (family,m,k,nu).
Split by whole flows before meshing.

* Training uses S with (m,k) in (0.75,1), (1.25,2), (1.75,1.5),
  nu in .04, .08, and grids (4,4,4), (6,4,4) in Cartesian product.
* Validation uses S with (m,k,nu) in (1,1.5,.05), (1.5,1.25,.07)
  on (5,5,4) and (4,6,4).
* Test uses S and P with (m,k,nu) in (1.1,1.75,.06), (1.6,2.25,.035)
  on (5,5,5), (8,4,4), (4,4,8). Twelve paired positions, four flows.
  The P envelope, pressure pattern and their combination are absent from
  fitting and selection. S holds out parameters only.

## Estimation and contrasts

Use a trilinear equal-order discretization, advective form, symmetric weak
stress, element vector Laplacian, steady SH with the geometric mean h and
independent positive multipliers of momentum and divergence stabilization.
Use tensor Gauss orders 4 for assembly and 8 for errors. The test solve starts
from zero for every arm. Require max scaled free residual below 1e-11
and backtracking on the Euclidean residual. Retain all failures.

Minimize F=log e_u + log e_p + 0.2 log d, using L2 errors and the L2 norm
of the computed divergence in base units. For training only, start each
log field at log(.25) and take six projected discrete adjoint descent steps,
each channel divided by its root mean squared gradient. Start at .8,
halve up to five times, take first strict decrease or stop. Bound both
channels in [1/128,4]. Re-solve with the accepted field. Fit one affine
ridge per channel to these log fields using standardized dimensionless
SH cell diagnostics, equal training-case weights, unpenalized intercept
and mean-square penalty coefficient .01. Clip log predictions to the
same bounds. No selection using any test errors.

Compare with SH, a directional rule (replace |u|²/h² by sum u_i²/h_i²,
h^-4 by mean h_i^-4 and h² in the continuity scale by 1/mean h_i^-2),
the case-balanced training log means, the uniform pair minimizing mean F
over all validation cases from {1/64,1/16,1/4,1,4}² (incomplete pairs
ineligible), the predicted casewise channel geometric means, and a
deterministic PCG64 permutation of cell pairs using seed 91200 plus
zero-based test index. The SH field supplies the features. Count its
additional solve explicitly. No latency or budget claim.

## Reporting and verification

Count joint wins in either direction (both errors strictly lower and
divergence ratio at most 1.2) and repeat requiring both error ratios at
most .95. Record ties, misses and missing pairs. Report paired geometric
means by family, per-case ratios and all attempts. No inference treating
meshes as independent flows. Verify the manufactured forcing, velocity
rank, wall values, pressure gauge, affine pressure balance, off-solution
tangent, discrete adjoint, similarity, reflections and axis permutations.
Evaluate SH and the frozen model on the first validation flow on at least
three cubic meshes. Repeat representative tests with higher integration
order and smaller solver tolerance. Keep adverse outcomes. This study
addresses numerical accuracy on steady manufactured problems only.
