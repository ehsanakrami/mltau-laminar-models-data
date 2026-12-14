# Open study: calibration, placement and price of stabilization multipliers

Steady incompressible Navier-Stokes equations, equal-order Q1/Q1 elements with SUPG/PSPG/LSIC stabilization, on
Cartesian meshes of the unit square and cube. This directory holds the solver, the design text of the study with
its checksum log, the programs of every experiment, and (under `results/`) every record behind Sections 3 to 7 of
the article. Requirements: Python 3.11 or later with NumPy, SciPy and SymPy; Matplotlib and a LaTeX installation
for the figures. Everything runs single-threaded; set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.

## Layout

| File | Content |
|---|---|
| `fem.py` | the solver: residual, exact tangent, Newton with fallbacks, errors, best-approximation errors, adjoint gradients with respect to the log multipliers; parameter laws through a small dictionary |
| `fem_split.py` | variant with a diagonal (directional) momentum parameter |
| `fem_graded.py` | the same solver on tensor-product meshes refined towards the walls; the law WN |
| `flows.py`, `flows_cavity.py` | manufactured flows (families S, P, wall layer L; 2D and 3D) and the regularized lid-driven cavity |
| `study.py` | laws by name, objective, uniform-pair calibration, per-cell optimization, cell diagnostics |
| `rules.py` | rules on cell diagnostics (ridge, affine, small network) and their training through the solver |
| `tests.py`, `tests_d2.py`, `tests_graded.py` | checks: agreement with the earlier three-dimensional study, tangent and adjoint by finite differences, convergence ladders, graded solver against the uniform one |
| `PROTOCOL.md`, `protocol.sha256` | design text of every experiment, deviations, and the log of SHA-256 checksums taken each time a part of the design or a program was fixed |
| `protocol_versions/` | the design text as it stood at one entry of the log (before the run of the pressure-pair control), kept so that this checksum can be verified |
| `run_x1.py`, `run_x1_nd.py`, `run_x1_retry.py`, `analyze_x1.py`, `compare_runs.py` | regime map (default, three untuned laws, per-case pairs); the two finest levels with a nested-dissection factorization; agreement of two runs |
| `run_x3.py`, `analyze_x3.py` | ceilings: per-cell, smoothed, transferred and mesh-independent fields, best rule of a class, permutation test |
| `run_x4.py`, `analyze_x4.py` | rules fitted on other flows (regression on per-cell fields; training through the solver) and their controls |
| `run_x5.py`, `analyze_x5.py` | cost of one solve and of the rule pipeline |
| `run_x7.py`, `analyze_x7.py` | cavity: fine-mesh references, every arm unchanged, observables |
| `run_x8.py`, `analyze_x8.py`, `run_x8_posthoc.py` | wall-graded meshes: four predictions fixed in advance; a control designed afterwards |
| `run_e.py`, `analyze_e.py`, `run_factorial.py` | small additions (divergence of the interpolant, weight of the divergence term, time-step term) and the two-constant factorial designed afterwards |
| `run_x4_posthoc.py`, `run_x1_start.py`, `analyze_x1_start.py` | post hoc controls designed after confirmatory records had been seen: the stored rules with an input that is constant on the training meshes held at its training value; the regime map and the factorial with the order of the first two Newton starts reversed (nodal interpolant first) and its analysis |
| `run_x4_ponly.py`, `analyze_x4_ponly.py` | post hoc control of the rule tests: uniform pairs fitted for the pressure error alone (on the training cases; on each test case, a ceiling) and the family pair without grad-div term, against the stored rules |
| `score_rule.py`, `tests_score.py`, `example_rule.py` | scoring of a new rule on the test roster of the article (see below) and its check |
| `verify_limits.py`, `tests_limits.py` | table of limits of the parameter laws: symbolic check of the formulas and check of the implemented laws at limiting arguments |
| `time_factorisation_2d.py`, `time_factorisation_3d.py` | time and fill of one sparse factorisation with the default and the nested-dissection ordering (third deviation of the design text) |
| `lemma/` | symbolic and numerical checks of the wall-row condition (its own README) |
| `results/` | records (`*.jsonl`, one JSON line per case), analysis summaries (`summary.json`, `summary.md`), generated value logs |

## Reproducing

1. Checks: `python3 tests.py`, `python3 tests_d2.py`, `python3 tests_graded.py`.
2. An experiment: each `run_*.py` prints its usage with `--help`; all are resumable (finished cases are skipped)
   and keep failed solves on record. The analysis programs take a record directory or record files as their
   arguments (see the first lines of each) and write `summary.json` and `summary.md` there; run them on a copy if
   the summaries shipped under `results/` are to be kept. Run times on one core range from minutes (small additions, wall-graded test) to tens of core hours
   (ceilings, trained rules).
3. Numbers, tables and figures of the article: from the paper directory, `python3 scripts/make_*_tex.py` writes
   the files under `data/elev_20261213/` that the LaTeX sources input (one macro per number, each with its
   definition), and `python3 scripts/plot_*.py` writes the figures under `figures/elev_20261213/`.

## Scoring a new rule against the ladder

`score_rule.py` scores a rule on the test roster of the article and prints the scorecard reported there for its
rules:

    python3 score_rule.py RULE [--groups i ii iii cavity] [--max-n N] [--workers W] [--out DIR]
                               [--recompute-comparators] [--study-starts] [--fresh SEED COUNT]
    python3 score_rule.py --list-training

The rest of this section is the contract under which a score is comparable with those of the article.

### The rule

RULE is a stored model (`.npz` as written by `run_x4.py`, or `.json` with the same keys: ridge, affine, network, or
a uniform `pair`) or a Python file defining `rule(features, problem)`. The rule returns positive multipliers
`(c_M, c_C)` of the SH parameters, shape (cells, 2); values outside [1/128, 4] are clipped as in the study,
`exp(clip(log m, log(1/128), log 4))`. A wrong shape, a non-finite or non-positive value, an exception raised by
the rule, or a failed default solve is a failure of the rule on that case: recorded, counted, not solved.
`example_rule.py` is the constant pair (1/3, 1/128).

What a rule may see. `features` is `study.cell_features(problem, z_SH)`, computed by `score_rule.py`: the 22
dimensionless (arcsinh-transformed) diagnostics of the default (SH) solution at the cell centres, one row per cell
in the order of the mesh (the body force at the cell centres enters them as data of the problem; the stored rules
R1 to R4 use nothing else). `problem` is a read-only view of the case
(`score_rule.RuleView`) with the mesh and the viscosity only: `d` (dimension), `grid` (cells per direction), `ne`
(number of cells), `hx` (cell edge lengths), `h` (cell length), `box` (edge lengths of the domain), `lo` (cell
origins), `xn` (node coordinates), `conn` (nodes of each cell) and `nu`. Its arrays cannot be written to.

What a rule may not see. The exact solution (on the cavity, the fine-mesh reference), its nodal interpolant, the
functions that give the forcing and the boundary data (they reach the rule only through the features), the solver,
the error norms and the best-approximation errors (floors).
Reading any attribute of the view other than those listed raises an `AttributeError` whose message says that the
exact solution is not available to a rule; on a scored case this is recorded as a failure of the rule.
`tests_score.py` checks this with a rule that calls `problem.exact`. The view closes the direct route only: a rule
must not import the programs of the study to rebuild the flow of a case, and must not read the records under
`results/` of the test cases (fields, pairs or errors).

### Training and validation

A rule may be fitted and selected on the training and validation cases of `run_x4.py` (`roster_2d`) only: 216
training cases (72 flows of the families S and P, each on three meshes) and 16 validation cases.
`python3 score_rule.py --list-training` prints them, one line per case with family, parameters (m, k), viscosity
and grid. On these cases anything may be used, including their exact solutions and the per-case pairs and per-cell
fields stored in `results/x4/2d/teachers.jsonl` and `results/x4/2d/teachers/`; the family pair of the scorecard was
fitted on the training cases, and the network rule R4 was selected among three seeds on the validation cases. The test roster must not be used
for fitting, for selection among rules, settings or seeds, or for early stopping.

### The test roster

`--groups` selects among the groups of the test roster as it is:

* `i`, `ii`: 36 cases on square cells. Group i holds four smooth flows (families S and P, each with two parameter
  pairs that are not in the training roster), group ii two wall-layer flows; each at two viscosities (0.05 and
  0.0125) on meshes with n = 16, 32 and 48 cells per side.
* `iii`: 4 cases on stretched cells (two smooth flows on 64 x 16 and 128 x 8 cells, viscosity 0.05). These are too
  few to rank rules on anisotropic cells.
* `cavity`: the 9 cavity cases of `run_x7.py` (viscosities 1/100, 1/400 and 1/1000 on n = 16, 32 and 64), scored
  with exact composite error integrals against the coth reference and, separately, the ST reference.

There are no wall-graded and no three-dimensional cases in the roster (the wall-graded experiment of `run_x8.py`
and the three-dimensional tests of `run_x4.py --set 3d` are not scored by this program). `--max-n N` keeps the
cases with at most N cells per side.

The test roster is fixed. A rule selected by repeated scoring on it would be fitted to it, and its scores would no
longer estimate its performance on new flows. `--fresh SEED COUNT` offers new flows in its place: COUNT flows of
the families S and P with (m, k) drawn uniformly from ranges that contain every (m, k) of the smooth flows of
`roster_2d` (training, validation and test), at the viscosities and meshes of group i (meshes limited by
`--max-n`), drawn with `numpy.random.default_rng(SEED)`. These cases have no records: SH, coth and the family pair are solved on the spot
(no per-case pair), and the scorecard prints the seed and the ranges. Use a seed that has not been used before
for each new evaluation; the draws depend on SEED, COUNT and `--max-n`.

### Starts of the solves

Every solve of the rule (the default solve whose features feed it, the rule's field, its replacement and its
permutations) uses one of two start modes:

* default (deployable): Newton from the zero start; on failure, continuation in the log multipliers in 4, then
  16 steps from the default pair (1, 1), whose solve is itself started from zero only. No solve uses the exact
  solution. A case where the default solve or the rule's solve fails under these starts is a failed case.
* `--study-starts`: the three starts of the study, of which the second uses the exact solution; reproduces the
  records of the article. The article used this mode: its records, and the comparators taken from them, were
  solved with these starts.

The comparators always come from the records (or, with `--recompute-comparators` and on fresh flows, are solved
with the three starts of the study). The records carry the start from which each solve converged, and the
scorecard states, per group, in how many cases each comparator converged only from the interpolant of the exact
solution or only by continuation. Under the deployable starts the stored rules R3 and R4 cannot be applied where
the default solve converged in the records only from the interpolant (wall-layer cases at the smaller viscosity
and one cavity case at the smallest viscosity): those cases fail, and some other solves of the wall-layer cases at
the smaller viscosity converge only by continuation. `tests_score.py` lists them for the cases it runs.

### What the scorecard reports

Per scope (groups i, ii, iii, all two-dimensional cases, the cavity against each reference, fresh flows):

* paired geometric means of the ratios of the velocity error e_u, the pressure error e_p and the divergence error
  of the rule to those of SH, coth, the family pair and the per-case pair, with the number of pairs, and joint wins
  in both directions (both errors lower and divergence ratio at most 1.2; and with a 5% margin);
* the same for the casewise geometric-mean replacement of the rule's field and for five random permutations of its
  cell values (PCG64 seeds 0 to 4; five pairs per case), and the rule against its own replacement and permutations;
* the number of cases, of cases where the rule converged and of failed cases; failed solves per arm; solves of the
  rule that converged only from a fallback start; the starts of the comparators;
* a reading line, which says "gain is placement" only if the rule's geometric means of e_u and e_p are below
  1 - 1e-9 against the family pair, against its own replacement and against its own permutations (joint wins use
  the strict inequalities of the article, so on a field that is uniform up to rounding they count rounding
  differences; the scorecard flags such fields).

All means are taken over the cases where the rule converged. A scope with failed cases is marked incomplete, and
so is the whole score; an incomplete score is not comparable with a complete one. `DIR/score.jsonl` holds one line
per case and is resumable; `DIR/rule.json` records the rule, the start mode and the roster, and a DIR holding
another one is refused; `DIR/scorecard.md` and `.json` hold the scorecard.

What it does not report. The scorecard lists the wall-clock time of the default solve, of the rule evaluation and
of all cases on the machine where it ran, but it does not compute the article's price metric, the time to equal
accuracy. In the study, `run_x5.py` times one solve and the rule pipeline, `analyze_x5.py` derives from these
timings the cost exponents, the cost ratio of the pipeline and the break-even condition, and
`scripts/make_price_tex.py` of the paper directory combines them with the test records into the times to equal
accuracy of the article. A new rule has to be timed in the same way, with its own pipeline, on the user's own
machine; times from different machines are not comparable.

### Checks

`python3 tests_score.py` checks that the view hides the exact solution and that a rule reading it fails on every
case with that message; that the stored rules R3 and R4 scored with `--study-starts` reproduce the errors of the
stored records (rule, replacement, permutations) to 1e-9 relative; that the scorecard of `example_rule.py` equals
that of the same uniform pair solved directly; it reports what R3 and R4 do under the deployable starts on the
same cases; and it scores `example_rule.py` on two fresh flows at n = 16.
