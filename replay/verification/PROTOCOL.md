# Verification of the residual-based incompressible solver

## Frozen design, 11 December 2026

The study tests the assembled operator and the source of differences between parameter choices. It uses prescribed analytical cases and the already scored benchmark cohort. The reserved pressure-ridge and Oseen evaluations retain their original selection status. Model fitting and selection are outside this verification study.

### Native temporal and kinetic-energy verification

Use the recovered native periodic pressure-gauge driver, with its executable and loader closure pinned in the run receipt. Solve unforced Taylor–Green on the unit square with velocity and pressure periodic, viscosity 0.01, unit density and \(\kappa=2\pi\). Initialize both analytical fields with the driver's gauge. The space-mean kinetic energy is \(\exp(-4\kappa^2\nu t)/4\). Use uniform affine rectangular Q1/Q1 elements, two BDF1 startup steps and BDF2 thereafter, exact terminal time and no step rejection or changes. Use the hand-coded Jacobian path, direct MUMPS, Newton absolute \(10^{-12}\) and relative \(10^{-11}\) tolerances, \(C_\nu=4\), \(C_{\rm LSIC}=1\), and output each step. The Tezduyar–Mittal label here designates the hand-coded, time-step-independent law. The score starts at the first solved state. Obtain the startup velocity for the work balance by interpolation on the mesh, verified by the pinned gauge fixture. Keep each exported accepted state.

| Study | Cases |
|---|---|
| Spatial | \(n=8,16,24,32\) square grids at \(\Delta t=0.000625\), \(T=0.05\), using the time-step-independent Tezduyar–Mittal law. |
| Temporal | \(n=24\), \(T=0.05\), \(\Delta t=0.01,0.005,0.0025,0.00125,0.0003125\), with the time-step-independent law and the production SH clock, using the finest of each arm as its comparison state. |
| Long-time | \(n=24\), \(\Delta t=0.01\), \(T=1.6\), one case for each of the two laws. |

Use the same finite-element interpolation and quadrature for discrete work and a separate higher-order rule for the analytical errors. Report \(L^2\) and \(H^1\) velocity errors, mean-free pressure \(L^2\), pressure-gradient error, divergence \(L^2\), signed integrated flux, and maximum absolute cell flux. Check the unregularized pressure moments and their sum with PSPG. Evaluate the signed assembled advective, viscous, pressure, stabilization and inertial work. Report the physical kinetic energy and the BDF2 increment and defect. Confirm the quadrature degree used by the driver. If the stored fields, coefficient evaluation or test reductions are insufficient to reproduce an assembled term, report the measured observables and the specific missing component.

The time-step-independent law can still vary with state and mesh. It defines a common spatial operator for the time ladder. The SH time ladder changes the spatial coefficients with the grid clock. Its differences measure the full configuration's sensitivity. Use adjacent same-mesh differences on the first four dyadic levels to estimate temporal order. For an order claim require tolerance sensitivity and the difference between the two finest reference runs (the extra reference uses \(\Delta t=0.00015625\)) to lie below 10% of the smallest scored difference. If the check cannot resolve an order, publish the differences and the reason. Use \(10^{-13}\) absolute and \(10^{-12}\) relative tolerances for the sensitivity repeat of the finest scored level.

### Independent operator and pressure-forcing control

Check affine Q1 with the vector-Laplacian and full symmetric-stress strong residual, holding the weak stress, geometry, body force, solver and gauges fixed. Use fixed divergence-free advection on a fixed geometry and a manufactured divergence-free velocity with smooth pressure, along with zero exact velocity and pure gradients from \(p=x-1/2\) and \(p=\sin(\pi x)\sin(\pi y)\). Compare the same SH scale and a fixed shared multiplier \(c=0.249\) as two calibration levels. Use three or four h levels for the smooth case. A reference built with Q2/Q1 can demonstrate finite-element verification and pressure-force sensitivity. Its response is measured independently of the Q1 control.

The full strong stress changes the residual by \(-\nu\nabla(\nabla\cdot u_h)\). This diagnostic addresses that term. A recovered Laplacian or orthogonal-subscale extension is a different experiment. Any further comparison with an inferred coefficient field requires logged proof that its frozen feature contract and admissible grid apply. The test stops at that claim boundary if those conditions have no qualifying implementation.

### Physical and cost evidence

Retain the archived 28 raw-field cavity/step observables and 18 periodic DFG trajectories using their actual grid and clock. For the vector-Laplacian/do-nothing DFG group use the same-form contract and three archived references. Recompute the functional comparisons from the archived six-cycle summaries and identify any raw-history readbacks separately. Show both lift and pressure errors. Keep the 0/86 symmetric-traction result in its own boundary and reference contract, along with the earlier incomplete resolution cohorts. The step inlet-flux differences preclude using those two levels to claim a fixed-forcing refinement effect. The established learned-model scope is 2D.

Choose MeluXina pilot resources from the repaired lifetime, memory and output size. Check the live launcher and budget before staging. Record scheduler terminal state, case convergence, wall time and complete readback for each attempted row. Store field/history files and logs in the research archive and keep digest-bound summaries and scripts with the paper.

### Supplementary classical 3D control

The additional classical reference is registered before its execution.
Use steady Stokes on the unit cube with \(Q_2/Q_1\) elements, homogeneous
velocity and a mean-zero pressure. The divergence-free velocity is the
horizontal curl of
\(\sin^2(\pi x)\sin^2(\pi y)\sin^2(\pi z)/\pi\).
Use \(p=\sin(\pi x)\sin(\pi y)\sin(\pi z)-8/\pi^3\), \(\nu=0.01\),
and exact forcing from the analytical derivatives. Use \(2^3,4^3,8^3\)
meshes and direct sparse solves. Evaluate velocity \(L^2\), its \(H^1\)
seminorm, pressure \(L^2\), divergence and the free residual. This is a
classical three-dimensional code and norm verification, with no learned arm.
