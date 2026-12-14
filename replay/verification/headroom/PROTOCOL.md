# Headroom study | design fixed before the confirmatory runs

Status: X1 roster frozen 13 December 2026 before the first X1 solve (digest in protocol.sha256); pilot observations are listed at the end.

## Question

For the equal-order Q1/Q1 SUPG/PSPG/LSIC discretisation of the steady Navier-Stokes equations, how is the error
gap between the paper's default parameter (SH) and the best-approximation floor of the mesh divided among

1. untuned literature parameter laws,
2. a calibrated uniform pair of multipliers (two numbers),
3. coefficient fields that a rule could produce (functions of local dimensionless cell data; mesh-independent fields),
4. unrestricted per-cell fields (the ceiling of any elementwise multiplier),

and what do deployed learned rules realise of items 3 and 4, at what cost?

## Discretisation

`fem.py`: the weak form, unknown ordering, quadrature (4 points per direction for assembly, 8 for errors on
n <= 16 per direction in 3D and all 2D meshes, 6 above), Newton tolerance 1e-11 and multiplier bounds
[1/128, 4] of the S53 study, generalised to d = 2, 3. Regression: the twelve primary S53 positions are reproduced
to 2.2e-16 relative in all four norms (tests.py).

Laws (`study.law`), all untuned:

| name | tau_M | tau_C |
|---|---|---|
| SH (default of the paper) | [4|u|^2/h^2 + (4 nu/h^2)^2]^(-1/2) | h^2/tau_M |
| ST (Shakib/Tezduyar constants) | [4|u|^2/h^2 + 9 (4 nu/h^2)^2]^(-1/2) | h^2/(4 tau_M) |
| metric (C_I = 36) | [u.G u + 36 nu^2 G:G]^(-1/2) | 1/(tau_M tr G) |
| coth | h xi(P)/(2|u|), P = |u|h/(2 nu) | |u| h xi(P) |

## Quantities

L2 velocity error e_u, mean-free L2 pressure error e_p, H1-seminorm velocity error, L2 norm of the discrete
divergence d; the L2 best-approximation floors of velocity (boundary values fixed) and pressure on each mesh.
Objective for every optimisation: F = log e_u + log e_p + 0.2 log d (the S53 objective). All ratios are reported
per quantity; no optimisation result is reported through F alone.

## Ceilings (each is an upper bound on the gain of the class below it, on the same case)

* per-case optimal uniform pair (ceiling of calibration);
* per-cell oracle field: bounded L-BFGS-B from the per-case pair, exact discrete adjoint gradients;
* mesh-independent oracle field: log multipliers on a fixed control lattice, bilinear/trilinear in space,
  optimised jointly on several meshes of the same flow and scored on a mesh not used in the optimisation;
* rule-class oracle: the parameters of a rule (affine map of the 22 S53 cell diagnostics; a small tanh network)
  optimised on the solver objective itself, in sample (one case) and jointly over a set of cases.

Local optimisers do not certify global optima. Every ceiling is therefore reported with its start, iteration
count and termination message, and is a lower bound on the true ceiling of its class.

## Deployed rules

* the frozen S53 two-output ridge (unchanged);
* rules trained on flows disjoint from the test flows: (a) regression on per-cell oracle fields, (b) training on
  the solver objective through the discrete adjoint. Inputs come from the SH solution of the same case, whose
  solve is charged to the rule.

## Rosters (whole flows are split before meshing)

### X1 regime map and convergence ladders (no fitting across cases)

Two dimensions. Flows: planar S and P at (m, k) = (1.1, 1.75) and (1.6, 2.25) (the S53 test tuples), and the
wall-layer flow L with (delta, k) = (4 nu, 1.5) and (8 nu, 1.0), whose layer thickness follows the viscosity.
Viscosities 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625. Square meshes with n = 8, 16, 32, 64, 128 cells per side.
Arms on every case: the four untuned laws; the per-case optimal uniform pair on the SH law and on the coth law
(starts (1, 1/128) and (1/4, 1/4), at most 40 L-BFGS-B iterations each).

Stretched meshes (two dimensions): flows S(1.1, 1.75), P(1.6, 2.25) and L(4 nu, 1.5); viscosities 0.05 and
0.0125; meshes (4n, n) with n = 8, 16, 32 and (16n, n) with n = 4, 8, 16. Arms: the four laws with the scalar
length h = (h_x h_y)^(1/2), the metric law and the coth law with directional lengths, and the per-case pair on SH.

Three dimensions. Flows: S and P at the two S53 test tuples. Viscosities 0.16, 0.08, 0.04, 0.02, 0.01. Cubic
meshes with n = 6, 8, 12, 16, 24 cells per side. Arms: the four untuned laws, the uniform pair (0.606864, 1/128)
fitted on the S53 validation flows, the frozen S53 ridge, and for n <= 12 the per-case optimal pair on SH.

Observed orders are computed between successive meshes of one flow and viscosity. A case whose Newton iteration
fails (after the continuation fallback of `robust_solve`) is recorded as failed and enters no ratio.

### X3 ceilings (addendum frozen before the first X3 solve)

All ceilings use the SH law, the bounds [1/128, 4] and the objective F. "Pair" is the per-case optimal uniform
pair of X1 (recomputed). Ratios are always learned-or-ceiling over pair, per quantity.

Two dimensions. Flows: planar S and P at (1.1, 1.75) and (1.6, 2.25), wall layer L(4 nu, 1.5); viscosities 0.05
and 0.0125; square meshes n = 8, 16, 32, 64.

a. per-cell oracle from the pair (at most 400 L-BFGS-B iterations) and from the SH start (1, 1); the lower
   objective is the ceiling, both are reported;
b. the same with the neighbour penalty lambda/N * sum (log-differences)^2, lambda = 1e-3, 1e-2, 1e-1;
c. transfer: every field of (a) and (b) from mesh n to mesh 2n by piecewise-constant prolongation;
d. mesh-independent field: K^2 lattice, K = 3, 5, 9, optimised jointly on n = 12, 16, 24 (at most 300 iterations
   from the n = 16 pair) and scored on n = 16, 32, 48, 64;
e. rule-class oracle, affine rule of the 22 S53 diagnostics of the SH solution (standardised with the statistics
   of the cases it is optimised on), start: zero slopes and the log pair as intercept, at most 300 iterations:
   (i) one case; (ii) jointly on n = 12, 16, 24 of one flow and viscosity, scored on n = 32 and 48;
   (iii) jointly on all flows, viscosities and n = 16, 32 of the roster;
f. the same three settings for a 22-16-16-2 tanh network (zero output weights at the start, at most 500
   iterations, seeds 0, 1, 2).

Three dimensions. The four S53 test flows (S and P at (1.1, 1.75, 0.06) and (1.6, 2.25, 0.035)); cubic meshes
n = 5, 8, 10. Items a (at most 300 iterations), c (5 to 10), e(i) and e(iii) (on n = 5 and 8). In addition, on the
twelve primary S53 positions and their doubled meshes: the frozen S53 ridge field, its casewise geometric-mean
replacement, and 20 random cell permutations of it (PCG64 seeds 0-19), all against the S53 validation pair
(0.606864, 1/128).

### X4 deployed rules (addendum frozen before the first X4 solve)

Whole flows are split before meshing; no test or validation flow, viscosity or mesh enters any fit.

Two dimensions. Training: planar S and P, (m, k) in {0.75, 1.25, 1.75} x {1.0, 1.5, 2.0}, viscosities 0.08, 0.04,
0.02, 0.01, meshes n = 12, 16, 24 (216 cases; a case whose SH solve or oracle fails is dropped and counted).
Validation: S and P at (1.0, 1.5) and (1.5, 1.25), viscosities 0.06 and 0.015, n = 16, 24 (used only to choose
between the seeds of the network and to stop nothing else). Test: (i) S and P at (1.1, 1.75) and (1.6, 2.25),
viscosities 0.05 and 0.0125, n = 16, 32, 48; (ii) a family absent from training, the wall layer L(4 nu, 1.5) and
L(8 nu, 1.0) at the same viscosities and meshes; (iii) stretched meshes (64, 16) and (128, 8) for S(1.1, 1.75) and
P(1.6, 2.25) at nu = 0.05.

Rules, all with the 22 diagnostics of the SH solution as inputs and two log multipliers as outputs:
R1 ridge regression (penalty 0.01, case-balanced weights) on per-cell oracle fields (item a of X3, 300 iterations);
R2 the same on smoothed oracle fields (lambda = 1e-2);
R3 affine rule trained on the mean solver objective of the training cases through the discrete adjoint
   (start: zero slopes, intercept = family pair; at most 300 iterations); also with one quarter and one half of
   the training flows (every fourth / second flow in roster order) for a learning curve;
R4 22-16-16-2 tanh network trained in the same way (at most 500 iterations, seeds 0, 1, 2; the seed with the
   lowest validation objective is reported, all three are recorded).

Controls on every test case: SH; the untuned coth law; the family pair (the uniform pair minimising the mean
training objective); the per-case pair; for each rule its casewise geometric-mean replacement and five random
permutations of its field (seeds 0-4).

Three dimensions. Training and validation cases of S53 unchanged. R1' the frozen S53 ridge; R3' the affine rule
trained on the mean solver objective of the twelve S53 training cases (same start convention, at most 200
iterations). Test: the twelve primary S53 positions, their doubled meshes and the twelve centred-study positions.
Controls: SH, coth law, ST law, the S53 validation pair, the per-case pair on the primary positions.

Endpoints. Paired geometric means of the error ratios (velocity, pressure, divergence, H1) of each rule to the
family pair and to the coth law, by test group; counts of joint wins in both directions under the strict criterion
(both errors lower, divergence ratio at most 1.2) and with a 5% margin on both errors; all failures kept.

### X5 cost (addendum frozen before the timing runs)

Single thread, one process at a time on otherwise idle cores, five repetitions, median reported. Two dimensions
n = 16, 32, 64, 128, 256; three dimensions n = 6, 8, 12, 16, 24; flows S(1.1, 1.75) at nu = 0.05 (2D) and 0.06
(3D). Timed: (a) assembly-and-solve of one problem from the zero start with a uniform pair; (b) the rule pipeline:
SH solve from zero, diagnostics, rule evaluation, corrected solve started from the SH solution; (c) the same with
the corrected solve started from zero. Newton iteration counts are recorded with each time.

### X7 physical transfer: regularised lid-driven cavity (addendum, frozen before its first solve)

Purpose: a wall-bounded flow without manufactured forcing, on which nothing has been fitted.
Two dimensions, unit square, zero body force, no-slip walls, lid velocity u_x(x, 1) = 16 x^2 (1 - x)^2 (zero at
the corners), nu = 1/100, 1/400, 1/1000. Reference: the Q1/Q1 solution with the untuned coth law on 512^2 cells,
reached by continuation in the viscosity; the same with the ST law is the second reference. Test meshes n = 16,
32, 64 (nested in the reference mesh). Errors are measured against the reference evaluated exactly (its bilinear
field) at the error points; floors are the best approximations of the reference on the test mesh.

Arms: SH, ST, metric and coth, untuned; the family pair and the rules R1-R4 of X4 exactly as trained there (inputs:
diagnostics of the SH solution of the cavity case); the per-case pair (fitted against the reference: a ceiling);
for each rule its casewise geometric-mean replacement.

Endpoints per case and arm: velocity L2, mean-free pressure L2, H1 and divergence; the share of the squared
pressure error in the two cell layers next to the walls; three observables with their relative error against the
reference: the lid force nu * integral of du_x/dy over the lid, the rms difference of the two centreline velocity
profiles, the rms difference of the pressure along the bottom wall. A conclusion is reported only if it holds
against both references; the difference between the two references is reported in the same norms.

If one 3D reference solve at 32^3 fits in memory and time, the cube with lid velocity
u_x(x, y, 1) = 256 x^2 (1 - x)^2 y^2 (1 - y)^2 at nu = 1/100 is added with test meshes n = 8, 16 and the arms SH,
ST, metric, coth, the S53 validation pair, the S53 ridge and the rule R3' of X4; because n = 16 is only half the
reference resolution there, its results are reported with the two-reference difference next to them.

### E-items (small additions, frozen before their runs)

E1. L2 norm of the divergence of the nodal interpolant of the exact velocity on every X1 mesh (no solve).
E2. Sensitivity of the uniform pair fitted on the four S53 validation cases to the weight of log d in the objective
    (0, 0.2, 0.5, 1), and of F to the continuity multiplier down to 1/1024 at the fitted momentum multiplier.
E7. Time-step term: the SH law with (2/dt)^2 added under the root, in the steady equations, on the wall-layer flow
    L(4 nu, 1.5), nu = 0.05, n = 16, 32, 64, for dt nu/h^2 = infinity, 1, 0.177, 0.05: pressure error and wall share.

### X8 wall-graded meshes: a prediction test of the wall-row condition (addendum, frozen before any solve on a graded mesh)

Purpose: the wall-row condition (tau_M nu / h_n^2 = 1/12 in the first cell layer, h_n the wall-normal spacing)
was derived and confirmed on uniform meshes. On a mesh refined towards every wall the smallest cell dimension is
the wall-normal spacing, so the condition predicts which untuned law is consistent there. The predictions below
are written before any solve on such a mesh; each is reported as confirmed or refuted with its counts.

Meshes: tensor-product meshes of the unit square, n cells per side, the same node distribution in both
directions, x_i = g(i/n), g(s) = 1/2 + tanh(beta (2 s - 1)) / (2 tanh beta), beta = 1.5 and 2.0;
n = 16, 32, 64, 128. A_w denotes the ratio of the largest to the smallest spacing of the distribution (the
aspect ratio of the first cell layer at mid-wall); it is computed from the mesh and reported.
Flows and viscosities: S(1.1, 1.75), P(1.6, 2.25), L(4 nu, 1.5); nu = 0.05 and 0.0125 (as on the stretched
meshes of X1). Solver, quadrature, tolerance, pressure node, norms and best-approximation errors as in X1, with
the cell lengths h_i of each cell, h = (h_x h_y)^(1/2) and h_min = min_i h_i evaluated per cell.

Untuned laws (six): SH, ST and coth with the scalar length h; the metric law (C_I = 36); the directional coth
law of X1; and the law WN defined here before the runs,
    tau_M = [4 sum_i u_i^2 / h_i^2 + 9 (4 nu)^2 / h_min^4]^(-1/2),   tau_C = h_min^2 / (4 tau_M),
which equals ST on square cells and has tau_M nu / h_min^2 = 1/12 at zero speed for every cell shape.
Wall coefficients at zero speed in a first layer of aspect ratio A = h_t / h_n >= 1, with
gamma = (1 + A^-4)^(-1/2): SH A/4; ST and coth A/12; metric gamma/24; directional coth sqrt(2) gamma/12; WN 1/12.
Calibration ceilings: the per-case pair on ST and on WN (procedure of X1) for n = 16, 32, 64.

Predictions (from the wall-row condition alone; it makes no statement about velocity or H1 errors, which are
reported without a prediction):
P1 order. Between n = 64 and n = 128 the observed pressure order of WN is at least 1.8 in at least 9 of the 12
   (flow, nu, beta) combinations, and that of SH is below 1.8 in at least 9 of the 12.
P2 grading. At n = 64 the ratio e_p(ST) / e_p(WN) is larger at beta = 2.0 than at beta = 1.5 in at least 5 of the
   6 (flow, nu) combinations and exceeds 1 in all 6 at beta = 2.0.
P3 ranking. Over the 24 cases with n = 64 or 128, WN has the smallest pressure error of the six untuned laws in
   at least 18 and SH the largest in at least 18.
P4 calibration. At beta = 2.0 and n = 32, 64 (12 cases) the per-case momentum multiplier on ST is below 0.5 in at
   least 10, and that on WN lies in [0.5, 2] in at least 10.
Also reported: velocity, H1 and divergence errors, the share of the squared pressure error in the two cell
layers next to the walls, the pressure error relative to its best-approximation error, and the fraction of the
log gain from SH to the per-case pair on ST that each untuned law recovers.
Implementation: a separate module for tensor-product graded meshes that reproduces the uniform solver to
round-off when the spacing is uniform; tangent and adjoint are checked by finite differences on a graded mesh
before the runs. No law, constant, mesh or threshold above is changed after the first solve.

## Reporting

All attempts are kept, failed solves included. Meshes of one flow are not independent samples. Pilot runs made
while designing the study (listed below) are not part of the confirmatory record.

## Deviations

D1 (13 December 2026, during X1). Newton from the zero start with backtracking failed in 26 of the first 144
two-dimensional X1 cases, all at nu <= 0.0125 and in every arm including the default. `Problem.robust_solve` now
tries the nodal interpolant of the exact solution as a second start before the multiplier continuation, and the
continuation is limited to 4 and 16 steps. The discrete problems, rosters and arms are unchanged. Cases finished
before the change keep their records; cases with a failed arm are rerun into separate files (`run_x1_retry.py`),
and every record states which start converged. Timings of X5 use the zero start only.

D2 (13 December 2026, before any X3, X4 or X5 confirmatory solve). An independent check of the code confirmed the
discretisation (residual, tangent, adjoint, norms, floors, manufactured flows) against separate implementations
and reported defects outside it, which were corrected:
(i) the exact fields at the error points were cached in a way that kept every problem in memory; they are now
cached per problem;
(ii) the coth function used a short series near small Peclet numbers (values accurate to 4e-12, one derivative to
7.5e-7); it now uses a longer series below P = 0.2 (all outputs accurate to 6e-12 or better). Records computed
before the change agree with the corrected law to within the Newton tolerance;
(iii) the 22 cell diagnostics were evaluated with the three-dimensional cell length (prod h_i)^(1/3) also in two
dimensions; they now use (prod h_i)^(1/d). Three-dimensional values are unchanged (1.6e-14); no two-dimensional
rule had been fitted or scored;
(iv) the rule trainers discarded the gradient of every cell whose output lay on a bound, which froze a channel
that starts on its bound; the derivative of the clip is now one-sided there;
(v) a trial point without a converged solve aborted an optimisation; it now receives the value 1e3 and a zero
gradient so that the line search backtracks, and the number of such points is recorded;
(vi) pooled rule training kept warm starts in the workers; they are now kept by the caller, and pooled and
serial training agree bit for bit.
Checks: tests.py (the twelve S53 positions to 2.2e-16; tangent and adjoint for every law) and tests_d2.py.

D3 (13 December 2026, before any solve of the three-dimensional regime-map level n = 24). With the sparse
factorisation of `fem.Problem.solve` one Newton step at n = 24 needs several times the memory and time of the
nested-dissection factorisation written for the cavity references (`run_x7.newton`, ordering "nd"); the level could
not be computed in the time available. The level n = 24 is therefore computed by `run_x1_nd.py`, in which the Newton
systems of the same discrete problem are factorised in nested-dissection order with threshold pivoting; the Newton
iteration, tolerance, starts and fallbacks are unchanged. On one flow at n = 8 the scores of all six arms of the
two factorisations agree to 3.9e-16 (relative). Flows, viscosities, arms and endpoints of the level are unchanged.
The same holds for the two-dimensional level n = 128 (30 cases not yet computed, 6 to be recomputed): there the
per-case calibrations make one case cost about an hour with the default factorisation. `run_x1_nd.py --set 2d` runs
the unchanged case program of the regime map with every solve and every adjoint system factorised in
nested-dissection order; on one flow at n = 32 the scores of the untuned arms agree with the default factorisation
to 6.1e-14, those of the two calibrated arms to 5.2e-14, and the calibrated pairs to 1e-14 (relative).
Amendment (13 December 2026, 05:39 UTC, before any record of the level n = 128 at viscosity 0.2 or 0.1 existed): at
these two viscosities the nested-dissection order is slower than the default factorisation, not faster. The
pressure diagonal of the stabilized system is weak there, threshold pivoting sets in and the factors fill (one
factorisation at viscosity 0.2: 5 s and 31 million entries with the default order, 26 to 54 s and 71 to 86 million
entries in nested-dissection order; at viscosity 0.05 with unit multipliers: 7 s against 1 s). The two instances
of `run_x1_nd.py --set 2d` that worked on these viscosities were stopped without a finished case, and the twelve
cases are computed with the registered default factorisation (`run_x1_nd.py --factor default`, which calls the
unchanged `run_x1.run`). The viscosities 0.05 and below at n = 128 stay with the nested-dissection order.
Also decided before these runs (see the run ledger of the study): the part of the regime map computed before D2 is
computed again with the final code, and the article reports the regime map from one state of the code.

X8, outcome note (after its confirmatory run): the four predictions were evaluated as worded by `analyze_x8.py`;
all four are REFUTED (P1: WN part 12 of 12, SH part 5 of 12; P2: 3 of 6 and 1 of 6; P3: 0 and 10 of 24; P4: 4 and
8 of 12). No threshold, law, mesh or count was changed.

D4 (13 December 2026, before any confirmatory timing run). The three-dimensional timing level n = 24 of X5 is not
run: with the factorisation of the timed solver one solve at that size takes about three quarters of an hour and the
level needs 25 of them. The three-dimensional timing ladder is n = 6, 8, 12, 16; the two-dimensional ladder is
unchanged. The timing runs are made one process at a time while other runs of the study occupy other cores of the
same machine; the load average of the machine is logged every minute during the timing runs and reported with them,
and only ratios within the same timing run are interpreted. A first timing attempt (two-dimensional units up to
n = 256, repetition 1) was stopped and set aside unanalysed when the machine became oversubscribed (load average
above 40 on 28 logical processors, of which 16 belong to 8 fast cores and 12 are slower cores): the timing process
was not pinned, so its units could run on cores of different speed. The confirmatory timing runs are pinned to one
fast core from which the other runs of the study are excluded by processor affinity; they started afresh.

Clarifications of wording (no roster, seed, bound, objective or limit is changed).
* X1, stretched meshes: the arms are SH, ST and coth with the scalar length, and the metric and coth laws with
  directional lengths. The continuity parameter of the directional coth arm is sqrt(s/q) xi(P); its momentum
  parameter coincides with the DSAT parameter of the article in two dimensions, its continuity parameter does not.
* X3 d: n = 16 is one of the meshes of the optimisation, so its score is in sample; the scores on n = 32, 48, 64
  are transfers to meshes not used. Only in-sample results are ceilings of a class.
* X4: test and validation flows and viscosities are disjoint from the training ones; the meshes n = 16 and 24
  occur in more than one split.
* X7 (written before its first confirmatory solve). (i) Errors against the fine-mesh reference are integrated
  exactly, with a composite rule on the cells of the reference mesh inside each test cell (the reference is
  bilinear only cell by cell, so the order-8 rule on the test cell is not exact: in the smoke runs it changed H1
  by up to 10%, velocity by up to 2% and pressure by less than 0.5%). The exact values are the reported ones; the
  values of the order-8 rule are kept in the records. (ii) The Newton systems of the reference solves are
  factorised with a nested-dissection ordering and threshold pivoting; the discrete problem, tolerance and
  iteration are those of the solver (agreement to 1e-15 on meshes where both factorisations run). (iii) A failed
  continuation step in the viscosity is bisected geometrically (at most four levels); every attempt is recorded.
  (iv) Each arm is solved once and scored against both references; the per-case pair is fitted against each
  reference separately. (v) Rules: R1-R4 (R4: the selected seed) with their geometric-mean replacements;
  the half- and quarter-data variants and the other seeds are not run on the cavity. (vi) Observables: the lid
  force from the nodal values on the lid; u_x on the vertical and u_y on the horizontal centreline; the pressure
  along the bottom wall made mean-free along that line; errors are relative L2 norms along each line. (vii) Wall
  share: cells within two layers of any wall. (viii) The three-dimensional reference is admitted only if one
  Newton step fits in 12 GB and the solve in 30 minutes of CPU time; otherwise the cube is reported as not run.
* E7: the time-step term enters tau_C through tau_M, as in the default law of the article.
* X5 (written before its first confirmatory run). The timed solves call the same three-start solve as every
  other experiment. Only units in which every timed solve converged from its stated start (zero, or the SH solution
  for the corrected solve of the pipeline) enter the medians; the analysis lists the excluded units.
* D1, wording. The 26 cases of D1 are cases in which Newton's method failed from the zero start and in the
  continuation fallback in at least one arm (the default among them in 13 cases, all six arms in 3); the phrase
  "in every arm" meant that every arm failed in at least one of the cases.
* Every ceiling is a local optimum from the stated start(s); the per-case pair has its continuity multiplier on
  the lower bound 1/128 in almost every case, so ratios to the pair depend on that bound.
* Paired ratios admit a case only if both arms have a converged solve; failures are counted by arm, viscosity
  and mesh.

## Pilot observations (13 December 2026, exploratory, not confirmatory)

3D, flows S(1.1,1.75) and P(1.6,2.25): SH is 1.6-2.5 (velocity) and 2-9.6 (pressure) times the floor on 5^3-10^3;
the per-case pair puts the continuity multiplier on its lower bound; bounded oracle fields lower pressure error
by 17-25% and velocity error by 3-5% relative to the per-case pair on 5^3 and 8x4x4. 2D, planar S: the untuned
coth law is close to the per-case pair at nu = 0.05; a per-cell oracle lowers pressure error by 42-47% there,
and the n = 16 oracle field transferred to n = 32 raises pressure error by 70% relative to the n = 32 pair.

X8, smoke run (13 December 2026; one flow, n = 16 only; made after the predictions P1-P4 were fixed and before the
confirmatory run; not part of the confirmatory record). The per-case momentum multipliers on ST and on WN were above
one at nu = 0.05 (1.6-1.9) and on the lower bound at nu = 0.0125, and WN did not have a lower pressure error than ST
(ratio e_p(ST)/e_p(WN) 0.92 and 1.01). The predictions, laws, meshes and thresholds were left as fixed.

## Post hoc controls (13 December 2026; NOT pre-specified; reported only with this label)

Written after confirmatory records had been seen, to test explanations of them. Their designs were fixed before
their own runs, but they are exploratory: no claim rests on them alone.
Correction (14 December 2026, found by an independent check of this log against the record files): the sentence
above is not true of the two-constant factorial. Its first launch (72 cases, n = 8 and 16) started at 03:23:11 UTC
on 13 December, about two minutes before its design and program were entered in `protocol.sha256` (03:25:04 UTC), and
had finished by then; the cases with n = 32 and 64 were computed afterwards. The other three controls were entered
before they were run (graded-mesh control 03:25:04 against 03:57:30; frozen-input control 06:07:13 against
06:07:13.9; start control 01:22:03 against 01:22:14 on 14 December). The amendments of D3 and D4 were entered 30 s
and 7 s after the runs they describe had been relaunched (05:39:53 against 05:39:23; 04:57:02 against 04:56:55);
no record of those runs existed at the time of the entries.
* Two-constant factorial (`run_factorial.py`), after the regime map had shown per-case pairs with c_M near 1/3 and
  c_C on the lower bound: uniform pairs (1, 1), (1/3, 1), (1, 1/128), (1/3, 1/128) on the SH law, on the
  two-dimensional regime-map cases with n <= 64 and the three-dimensional ones with n <= 12. Question: how much of
  the gain of the calibrated pair comes from the momentum constant and how much from the continuity constant.
* Continuity-parameter control on wall-graded meshes (`run_x8_posthoc.py`), after the first 30 of the 48 X8 records
  had been seen: the momentum parameters of ST, WN and coth combined with the continuity parameters h^2/(4 tau_M),
  |u| h xi(P) and none, on the X8 roster without calibration. Question: whether the pressure errors of the untuned
  laws on these meshes differ mainly through the continuity parameter.
* Frozen-input control of the rule tests (`run_x4_posthoc.py`), after the confirmatory rule tests (X4, complete)
  had shown the rules trained through the solver on the bounds of the box in every cell of the four stretched test
  cases, and an independent check of the records had traced this to one input (index 15 of the 22 diagnostics, a
  function of the cell aspect ratio) that is constant on the square cells of all training cases: its training
  scale is the lower clip 1e-8 of the standardisation, so its standardised value on stretched cells is of order
  1e8. The control evaluates the same stored rules (R1, R2, R3, R3 on half and a quarter of the flows, the selected
  R4) with every input whose training scale is on that clip held at its training mean; nothing is refitted. On the
  four stretched cases each rule is solved with its field, its casewise geometric-mean replacement and five
  permutations (seeds 0-4); on the 36 square-cell cases only the largest change of the log multipliers is recorded.
  Comparators are those of the confirmatory records. Question: do the rules transfer to stretched cells once the
  degenerate input is removed, or do they still lose to the family pair? The confirmatory result (the rules as
  trained and deployed) stands as recorded whatever the answer.
* Start control of the regime map and of the two-constant factorial (`run_x1_start.py`), 14 December 2026, after
  all confirmatory regime-map records were complete. Trigger: the comparison of the superseded first regime-map run
  with the final one (`compare_runs.py`) showed one case (wall-layer flow L(4 nu, 1.5), nu = 0.00625, n = 64) in
  which the same uniform pair on the coth law has two converged solutions of the same discrete problem (pressure
  error 25.4 from the zero start, 0.242 from the nodal interpolant). A scan of the final records then found 27
  converged arm solves of the two-dimensional regime map with a velocity error above half the norm of the exact
  velocity, 26 of them at nu = 0.00625, and a probe of three cases (nu = 0.00625 and 0.0125, wall-layer flows,
  n = 32 and 64, the four untuned laws, both starts) confirmed the mechanism: from the zero start Newton's method
  converges, for some laws, to a second solution far from the exact one (pressure errors 7 to 55 times the norm of
  the exact pressure, against 0.4 to 0.8 from the interpolant) and fails for other laws, which then reach the
  solution next to the interpolant through the registered second start. The registered records can therefore hold
  two solution branches within one case. Control: every case of the two-dimensional, stretched and
  three-dimensional regime map and of the factorial is computed again with the unchanged case programs
  (`run_x1.run`, `run_x1_nd.run`, `run_factorial.run`) and the order of the first two starts reversed: nodal
  interpolant first, then the zero start, then continuation; per-case pairs are calibrated again in the same way;
  the factorisation of each level is that of the registered run. Fixed before the control was run: an arm solve
  counts as changed if both solves converged and one of the four errors differs by more than 1e-6 (relative), or if
  one solve converged and the other failed; the registered records remain the confirmatory result and are reported
  as recorded; every statement of the regime map and of the factorial is reported on both record sets wherever they
  differ. Questions: how many registered arm solves change, by viscosity, mesh, flow and arm; which statements hold
  on both record sets. Four small cases were solved with the control program before this entry was written, to test
  the program (nu = 0.00625, n = 16, one wall-layer flow, regime map and factorial; nu = 0.2, n = 8; one
  three-dimensional case with n = 6); their output was not kept.
* Pressure-pair control of the rule tests (`run_x4_ponly.py`), 14 December 2026, after the confirmatory rule tests
  and the frozen-input control were complete, in an independent critical reading of the full draft of the
  article. Objection: the family pair and the rules trained through the solver minimise the same objective F, but
  the gain of the rules over the family pair on the test cases is in the pressure error alone (R4 on groups i and
  ii: 0.650 and 0.529 times the pressure error of the family pair at 1.04 and 0.927 times its velocity error), and
  no uniform pair fitted for pressure alone had been tested. Control: (a) the pressure pair, the uniform pair
  minimising the mean of log e_p over the 216 training cases, fitted with the program, starts, bounds and iteration
  limit of the family pair; (b) on each of the 40 test cases the pair minimising log e_p of that case (starts and
  limit of the per-case pair), a ceiling of the uniform class because it uses the exact solution of the test case;
  (c) the family pair with the continuity multiplier set to zero, to measure what the lower bound 1/128 of the box
  leaves of the grad-div term. Rules and comparators are those of the confirmatory records; nothing else is
  refitted. Fixed before the control was run: the measures are the geometric means, over the cases of a group, of
  the pressure and velocity errors of R3 and R4 relative to (a) and to (b); if the pressure error of a rule is not
  below that of the pressure pair (a) in the geometric mean of a group, the article states that the pressure gain
  of that rule in that group is available from a uniform pair fitted for pressure and does not attribute it to
  placement; the comparison with (b) is reported as a comparison with a ceiling; the confirmatory endpoints (ratios
  to the family pair and to coth, replacement and permutation controls) stand as recorded whatever the outcome.
  One training fit of two iterations on three cases and one test case were run with the program before this entry
  was written, to test it; their output was not kept.
