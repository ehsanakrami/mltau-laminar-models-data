# Guide to the open study

The open study is a self-contained numerical study of stabilization multipliers for the steady incompressible
Navier-Stokes equations with equal-order Q1/Q1 elements (SUPG, PSPG and grad-div terms) on Cartesian meshes of
the unit square and cube. It lives in [`replay/verification/headroom/`](../replay/verification/headroom/); that
directory has its own README with the full file list.

## The pieces

| Piece | Where | What it does |
|---|---|---|
| Solver and adjoint | `fem.py` (400 lines) | residual, exact tangent, Newton with fallback starts, errors and best-approximation errors, gradients of the errors with respect to the per-cell multipliers through the discrete adjoint |
| Flows | `flows.py`, `flows_cavity.py` | manufactured families S, P and the wall-layer flow L in two dimensions, S and P in three, a regularized lid-driven cavity |
| Laws and optimization | `study.py`, `rules.py` | parameter laws by name, uniform-pair calibration, per-cell optimization, rule classes and their training through the solver |
| Experiments | `run_*.py`, `analyze_*.py` | one program per experiment of the design text; all resumable, failed solves stay on record |
| Design | `PROTOCOL.md`, `protocol.sha256`, `protocol_versions/` | what was fixed before each run, deviations, post hoc controls, and the checksum log |
| Records | `results/` | one JSON line per case; `results/README.md` maps directories to experiments |
| Scoring | `score_rule.py`, `example_rule.py`, `tests_score.py` | scorecard of a new rule against the stored comparators |
| Wall-row condition | `lemma/` | symbolic derivation checks and the convergence records behind the lemma |

## Experiments and their records

| Experiment | Program | Records | Status in the design |
|---|---|---|---|
| Regime map: default, three untuned laws, per-case pairs (180 + 36 + 100 cases) | `run_x1.py`, `run_x1_nd.py` | `results/x1/` | pre-specified |
| Ceilings: per-cell, smoothed, transferred and mesh-independent fields, best rule of a class | `run_x3.py` | `results/x3/` | pre-specified |
| Rules fitted on other flows and their controls | `run_x4.py` | `results/x4/` | pre-specified |
| Cost of one solve and of the rule pipeline | `run_x5.py` | `results/x5/` | pre-specified |
| Lid-driven cavity | `run_x7.py` | `results/x7/` | pre-specified |
| Wall-graded meshes: four predictions | `run_x8.py` | `results/x8/` | pre-specified; all four refuted |
| Two-constant factorial | `run_factorial.py` | `results/factorial/` | post hoc |
| Continuity-parameter control on graded meshes | `run_x8_posthoc.py` | `results/x8/` | post hoc |
| Frozen-input control of the rules | `run_x4_posthoc.py` | `results/x4/2d/posthoc_frozen_input.jsonl` | post hoc |
| Start control of the regime map | `run_x1_start.py` | `results/x1_start/` | post hoc |
| Uniform pairs fitted for pressure alone | `run_x4_ponly.py` | `results/x4/2d/posthoc_pressure_pair.jsonl` | post hoc |

"Pre-specified" means fixed in `PROTOCOL.md` before the first confirmatory solve of the experiment, with a
checksum in `protocol.sha256`; the log is kept by the authors and is not an external registration. The design
text lists four deviations and says when each post hoc control was entered relative to its run.

## Running things

Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`; all commands from `replay/verification/headroom/`.

```bash
python tests.py            # tangent and adjoint by finite differences, convergence ladders (about 35 s)
python tests_d2.py         # two-dimensional solver (5 s)
python tests_graded.py     # graded-mesh solver against the uniform one (25 s)
python tests_limits.py     # limits of the parameter laws
python tests_score.py      # scoring program; reproduces the stored rules exactly (3 min)

python run_x8.py --help    # every experiment program prints its usage
python score_rule.py --list-training
python score_rule.py example_rule.py --groups i --max-n 16 --out /tmp/score-example
```

Run times of the experiments on one core range from minutes (wall-graded test, small additions) to tens of
core hours (ceilings, trained rules); the records of all of them are stored, so nothing has to be rerun to
check a number.

## From records to the manuscript

From `replay/`:

```bash
python scripts/make_calibration_tex.py   # Section 5 and its supplement: numbers and tables
python scripts/make_e_tex.py
python scripts/make_placement_tex.py     # Section 6
python scripts/make_price_tex.py         # Section 7
python scripts/make_protocol_tex.py      # design section of the supplement
python scripts/plot_regime_map.py        # and the other plot_*.py: figures
```

Each number of the result sections is one LaTeX macro in `data/elev_20261213/*_numbers.tex`, preceded by a
comment that defines it and names its record file. The generators reproduce these files byte for byte; the
continuous-integration workflow of this repository checks that on every push.

## Scoring your own rule

A rule is a Python file with a function that receives a read-only view of the case (mesh, viscosity) and the
22 diagnostics of the default solution, and returns the two multipliers per cell. It cannot read the exact
solution. Fit and select only on the training and validation cases listed by `--list-training`; the test cases
are fixed, and `--fresh SEED COUNT` draws new flows of the two planar families when repeated evaluation is
needed. The full contract, the two start modes and what the scorecard does not compute (time to equal
accuracy) are in the README of the open study.
