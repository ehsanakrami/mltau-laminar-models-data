# Three-dimensional verification and separate neural pilot

This folder contains the full independent steady experiment in S53.
The pressure-ridge similarity test lives in ../similarity. No cluster
account, storage mount or native solver is needed for either steady test.
All meshes and loads are generated locally.

## Reproduce the fields and decisions

Use Python 3.11 or later with NumPy and SciPy. The independent audit also
uses SymPy. The recorded versions are Python 3.14.4, NumPy 2.3.5,
SciPy 1.16.3 and SymPy 1.14.0. Run in this directory with a fresh output
path and no Python optimization flag. Adjust workers to available memory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c protocol.sha256
sha256sum -c sensitivity.sha256
sha256sum -c centering.sha256
python3 checks.py > repeated-checks.json
python3 analyze.py > repeated-score.json
python3 independent.py > repeated-audit.json
python3 experiment.py rebuilt/results --workers 4
python3 sensitivity.py rebuilt/results rebuilt/followup --workers 4
python3 centering.py rebuilt/results rebuilt/followup rebuilt/centered --workers 4
python3 analyze.py rebuilt > rebuilt/score.json
python3 independent.py rebuilt > rebuilt/audit.json
```

All comparisons use errors evaluated by quadrature in the unit cube.
The readback recomputes the discrete residuals, fields and scores from
the saved states. Compare numerical values with the recorded JSON
files. Different linear solvers can change roundoff and the last
digits at a local optimum. The raw arrays are compressed NumPy archives
without Python objects. Cell enumeration has z fastest. Nodal vectors
are ordered by component u, v, w, p, then x, y, z with z fastest. The
first pressure node is fixed. Each multiplier array has one row per
cell and two columns in momentum, continuity order.

| Path | Scope |
|---|---|
| PROTOCOL.md and IMPLEMENTATION.md | Before training, including the amended 36-pair control and seeds |
| results/training.json and teachers.npz | Predictor and descent history, 960 rows of features and log targets, 12 final teacher solutions |
| results/validation.json and validation.npz | All 144 uniform validation solves in case-major order |
| results/model.json | Intercepts, training statistics, regression coefficients and grid-selected pair |
| results/results.json and states.npz | 84 primary solves, 28 integration and tolerance checks, six refinement solves |
| SENSITIVITY.md and followup/ | Two validation traces, 12 extra uniform comparisons, 96 higher-order solves and 96 doubled-grid solves |
| CENTERING.md and centered/ | Fixed geometric-mean design and 180 further solutions on four further manufactured flows from two new parameter tuples |
| score.json | Paired geometric means, every ratio, family summaries, directional decisions and quadrature sensitivity |
| independent.py | Stand-alone reconstruction of saved states for both studies |

In score.json the learned and control count keys mean numerator and denominator, respectively, including when the numerator is a constant or a centered field. A neither outcome includes trade-offs.

The 658 stored solutions exclude intermediate optimization iterates.
The 211 training solver calls comprise 12 SH predictors, 12 starting
solutions and 187 trial solves. Of those trials 72 decreased the
objective enough for acceptance. Each of the 15 continuous-optimization
objective evaluations comprises four validation solves. The two
post hoc checks leave the initial results intact. They are reported
separately. Doubling a grid does not add a new flow.

## Independent GPU workflow check on 2D data

S54 concerns log targets of the archived teachers. Each fold withholds
one flow family. No weights from this pilot enter S53. Verify the four
saved models with NumPy only.

```bash
(cd pilot && sha256sum -c SHA256SUMS)
python3 gpu_pilot.py ../similarity/release pilot --check
```

Optional refitting uses PyTorch 2.9.1 in double precision. For a CPU run,
make an empty directory and pass it as the second argument with --cpu.
For the recorded GPU run, the files gpu_pilot.py and pilot.sbatch were
placed beside the unchanged planned_cases.json, qualified_teachers.npz
and LICENSE from ../similarity/release. SHA256SUMS covered these five
files. The script body ran under an existing four-GPU interactive Slurm
allocation. The example launcher contains site-specific account and
module names. It is not executed during replay. The recorded host
execution times include initialization and are unsuitable for speed
comparisons. All four held-family mean squared errors exceeded the
fold-specific constant errors.

`held_family_ridge.py` refits the pressure ridge post hoc on the four held-family folds of the teacher pilot (design of `gpu_pilot.design`, penalties 1e-3 to 10) and writes `results/held_family_ridge.json`; it needs only `../similarity/release/qualified_teachers.npz` and runs in a second: `python3 held_family_ridge.py > results/held_family_ridge.json`.
