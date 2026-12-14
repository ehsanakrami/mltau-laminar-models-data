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

Clarifications of wording (no roster, seed, bound, objective or limit is changed).
* X1, stretched meshes: the arms are SH, ST and coth with the scalar length, and the metric and coth laws with
  directional lengths. The continuity parameter of the directional coth arm is sqrt(s/q) xi(P); its momentum
  parameter coincides with the DSAT parameter of the article in two dimensions, its continuity parameter does not.
* X3 d: n = 16 is one of the meshes of the optimisation, so its score is in sample; the scores on n = 32, 48, 64
  are transfers to meshes not used. Only in-sample results are ceilings of a class.
* X4: test and validation flows and viscosities are disjoint from the training ones; the meshes n = 16 and 24
  occur in more than one split.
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
