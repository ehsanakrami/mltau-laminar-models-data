# Records of the open study

One directory per experiment: the records written by the runner (`*.jsonl`, one JSON line per case or unit), the
output of its analysis program (`summary.json`, `summary.md`), run logs and the stored arrays where an experiment
keeps them. The programs are in the parent directory; the design text is `../PROTOCOL.md` with its checksum log
`../protocol.sha256`. Numbers and tables of the article are generated from these files by `scripts/make_*_tex.py`
and its figures by `scripts/plot_*.py` (see the README of the parent directory).

| Directory or file | Content |
|---|---|
| `x1/` | regime map, final code: `x1_2d.jsonl` (n <= 64), `x1_2d_n128_{a,b,c}.jsonl` (n = 128; a with the default factorisation, b and c in nested-dissection order, marked in the records), `x1_stretched.jsonl`, `x1_3d.jsonl` (n <= 16), `x1_3d_n24*.jsonl` (n = 24, nested-dissection order). Also the outputs of the agreement checks of the two factorisations (`nd_check_*.log`) and of the timing of single factorisations (`factorisation_times_*.log`) |
| `x1_first_run/` | the superseded first run of the regime map (part of it computed before two code corrections); kept for the comparison of the two runs only |
| `x1_compare/` | agreement of the first run with the final records (`compare_runs.py`); see its README |
| `x1_start/` | post hoc start control: regime map and factorial with the nodal interpolant as the first Newton start (`run_x1_start.py`), and `summary.*` of `analyze_x1_start.py` |
| `factorial/` | post hoc two-constant factorial |
| `x3/` | ceilings (`2d.jsonl`, `3d.jsonl`) and the permutation test of the earlier three-dimensional rule (`perm3d.jsonl`), with the optimized fields as `*.npz` |
| `score_deployable/` | scorecards of the stored rules R3 and R4 written by `score_rule.py` with its default, deployable starts (zero, then continuation; no start from the exact solution) on the test cases with at most 48 cells per side: `python3 score_rule.py results/x4/2d/models/R3.npz --groups i ii cavity --max-n 48 --out results/score_deployable/R3` and the same with `R4_s0.npz` |
| `x4/` | rules: training fields, fits, models and tests in two and three dimensions; `launch.json` holds the launch commands and numbers of worker processes of the two runs, which the record files themselves do not hold; `2d/posthoc_frozen_input.jsonl` is the post hoc frozen-input control and `2d/posthoc_pressure_pair.jsonl`, with `posthoc_pressure_pair_summary.json` and `.md`, the post hoc pressure-pair control (uniform pairs fitted for the pressure error alone; the family pair without grad-div term) |
| `x5/` | timing: `x5_2d.jsonl`, `x5_3d.jsonl`, the machine load during the reported runs (`load.log`) and during a first attempt that was set aside (`first_attempt_load.log`; its timing records are not included) |
| `x7/` | cavity: references, tests, observables |
| `x8/` | wall-graded meshes: confirmatory records and the post hoc continuity-parameter control |
| `e/` | small additions (divergence of the interpolant, weight of the divergence term, time-step term) |
| `*_values.json`, `tests_limits.out`, `verify_limits.out` | values behind the generated macros; outputs of the two checks of the table of limits |

Notes.
* Some record files hold the same key more than once, because two resumable instances of a runner overlapped
  (`x1/x1_2d.jsonl`: 174 lines for 144 cases; `x1/x1_3d_n24*.jsonl`: 36 lines for 20 cases; the control files of
  `x1_start/` likewise). Records with the same key are identical; the generators keep the last one and report the
  count.
* Every arm of a record states the start from which its solve converged (`given`: the zero start, or the previous
  solution inside a calibration; `interpolant`: the nodal interpolant of the exact solution; `continuation4/16`).
  The first run has no such field in its first 144 two-dimensional records.
* Failed solves are kept on record with their message.
