# Learned stabilization of incompressible flow: open study, trained models and records

[![Verification](https://github.com/ehsanakrami/mltau-laminar-models-data/actions/workflows/verify.yml/badge.svg)](https://github.com/ehsanakrami/mltau-laminar-models-data/actions/workflows/verify.yml)
[MIT licence](LICENSE) · version 0.2.0 · [DOI of version 0.1.1](https://doi.org/10.5281/zenodo.24046881)

Code, trained models and numerical records for the manuscript

> E. Akrami and Y. Delauré, *Learned stabilization of incompressible flow: what calibration recovers, what
> placement adds and what it costs* (not yet published).

The study asks what a comparison of a learned stabilization parameter with a default formula contains, for
equal-order Q1/Q1 finite elements with SUPG, PSPG and grad-div terms in steady laminar flow: a correction of
constants, a spatial placement, and a cost. Everything behind the answer is here: a small finite-element
solver with its discrete adjoint, the design text of every experiment with its log of checksums, every record,
the trained rules, the scripts that regenerate every number, table and figure of the result sections, and a
program that scores a new rule against the same comparators.

## What is in the repository

| Path | Content |
|---|---|
| [`replay/verification/headroom/`](replay/verification/headroom/) | **The open study.** Solver and adjoint (`fem.py`), manufactured flows, parameter laws, calibration, per-cell optimization and rule training (`study.py`, `rules.py`), the program of every experiment (`run_*.py`, `analyze_*.py`), tests, and the design text `PROTOCOL.md` with its checksum log `protocol.sha256` |
| [`replay/verification/headroom/results/`](replay/verification/headroom/results/) | Every record of the open study: one JSON line per case, with summaries and run logs (regime map, ceilings, rule tests, timing, cavity, wall-graded meshes, post hoc controls) |
| [`replay/verification/headroom/results/x4/2d/models/`](replay/verification/headroom/results/x4/2d/models/) | **Trained rules of the open study** (ridge rules R1 and R2, affine rule R3, network rule R4 with all three seeds, the calibrated pair); model card: [`docs/MODEL_CARD_RULES.md`](docs/MODEL_CARD_RULES.md) |
| [`replay/verification/headroom/score_rule.py`](replay/verification/headroom/score_rule.py) | Scores any new rule on the test cases of the manuscript; the contract is in the [README of the open study](replay/verification/headroom/README.md#scoring-a-new-rule-against-the-ladder) |
| [`replay/verification/headroom/lemma/`](replay/verification/headroom/lemma/) | Symbolic and numerical checks of the wall-row consistency condition |
| [`replay/scripts/`](replay/scripts/), [`replay/data/`](replay/data/), [`replay/figures/`](replay/figures/) | Generators of every number and table file and of every figure, with their outputs |
| [`replay/verification/brick3d/`](replay/verification/brick3d/), [`similarity/`](replay/verification/similarity/), [`cost_study/`](replay/verification/cost_study/) | Three-dimensional rule study, similarity test of the pressure ridge with an independent steady solver, derived cost data of the production solver |
| [`models/accepted_history_networks/`](models/accepted_history_networks/) | Weights of the six accepted-history networks and of six pressure-targeted networks of the production solver, with their model card and inference fixtures |
| [`models/pressure45/`](models/pressure45/), [`data/pressure45/`](data/pressure45/), [`src/`](src/), [`examples/`](examples/) | Pressure ridge and its matched constant, the 45 qualified teachers, inference package and examples (release 0.1.1) |
| [`verification/linear_pressure/`](verification/linear_pressure/), [`experimental/`](experimental/) | Finite linear-response certificate and earlier response-operator experiments (release 0.1.1) |

A guide to the open study is in [`docs/OPEN_STUDY.md`](docs/OPEN_STUDY.md).

## Quick start

Python 3.11 or later; the records were produced with Python 3.14, NumPy 2.3.5, SciPy 1.16.3 and SymPy 1.14.0
(`requirements-replay.txt`). Everything runs single-threaded on a laptop.

```bash
python -m pip install -r requirements-replay.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# 1. solver, tangent, adjoint and limit checks (about one minute)
cd replay/verification/headroom
python tests.py && python tests_d2.py && python tests_graded.py && python tests_limits.py

# 2. score a rule on the test cases of the manuscript (seconds on the coarse meshes)
python score_rule.py example_rule.py --groups i --max-n 16 --out /tmp/score-example
python score_rule.py results/x4/2d/models/R4_s0.npz --groups i ii --max-n 16 --out /tmp/score-R4

# 3. regenerate every number and table of the result sections from the records (seconds)
cd ../..
for g in calibration e placement price protocol; do python scripts/make_${g}_tex.py; done
git status --short data        # no change: the files come out byte for byte
```

The inference package of release 0.1.1 is unchanged:

```bash
python -m pip install -e .
python examples/predict_pressure45.py
python -m unittest discover -s tests -v
```

## What the study found

- **Constants.** At a no-slip wall of isotropic Q1/Q1 cells the consistency defect of the low-order PSPG term
  cancels in the wall rows for exactly one diffusive constant, τν/hₙ² = 1/12. A common default has three times
  this value and, in two dimensions, a pressure order of about 3/2 instead of 2. An untuned literature law
  recovers about nine tenths of the logarithmic pressure gain of a per-case calibrated pair on square and cubic
  cells, most of them at cell Péclet numbers below one.
- **A refuted extension.** Four predictions drawn from the wall-row condition for wall-graded meshes, written
  down with their thresholds before the graded solver existed, were all refuted.
- **Placement.** Per-cell fields optimized with the adjoint show headroom beyond the constants. Rules regressed
  on such fields realize none of it on unseen flows. A network rule trained through the solver reaches 0.53 to
  0.65 times the pressure error of the calibrated pair on square-cell flows like its training set, which uniform
  pairs fitted for pressure do not reach; the gain does not carry over to cell shapes absent from training, to
  three dimensions or to a lid-driven cavity.
- **Price.** A rule needs a default solve before its corrected solve. With the corrected solve started from
  zero, the best rule needs 0.98 to 1.23 times the time of its comparators to reach their pressure error; no
  rule pays in velocity, and training is not charged.

Adverse results are kept with the same prominence as favourable ones, in the records and in the manuscript.

## Design text and checksum log

The flows, meshes, arms, starts, iteration limits, seeds, objective and endpoints of each experiment were fixed
in [`PROTOCOL.md`](replay/verification/headroom/PROTOCOL.md) before its first confirmatory solve, and the
SHA-256 checksum of the design text and of the programs was appended to
[`protocol.sha256`](replay/verification/headroom/protocol.sha256) each time. The log is kept by the authors:
this is internal pre-specification, not registration with an external registry. Deviations are listed in the
design text, and five controls designed after confirmatory records had been seen are labelled post hoc wherever
they are used.

## What is not here

- The two-dimensional production solver and its training code are private. Its learned models are released as
  weights with inference code and fixtures; results that rest on its per-call records can be reproduced here
  only from the stored summaries.
- The weights of the spatial network ML-S, the broader training corpora, accepted-state histories and raw
  fields of the production solver.
- The manuscript itself.

In the archived solver logs and provenance files of earlier runs under `replay/native_tgv/`,
`replay/pressure_ridge/` and `replay/verification/`, absolute paths of the machines that produced them were
replaced by the placeholders `<SOURCE>`, `<DATA>` and `<HOME>`, and the user name in the solver banner by
`user`; digests recorded inside those files refer to the files before this replacement. Nothing else differs
from the archive submitted with the manuscript; `replay/SHA256SUMS` lists the files as they are here.

## Versions

| Version | Content | Identifier |
|---|---|---|
| 0.2.0 | adds the open study (solver, adjoint, design text, records, rules, scoring program, generators) and the accepted-history network weights | tag [`v0.2.0`](https://github.com/ehsanakrami/mltau-laminar-models-data/tree/v0.2.0) |
| 0.1.1 | pressure ridge, teachers, inference package, linear-response certificate | [doi:10.5281/zenodo.24046881](https://doi.org/10.5281/zenodo.24046881), tag `v0.1.1` |

Files of release 0.1.1 are unchanged in 0.2.0. `MANIFEST.json` lists every file with its size and SHA-256;
`python scripts/verify_inventory.py` checks the working tree against it.

## Data and provenance

All numerical data are generated by simulation or deterministic postprocessing. No generative image model supplies plotted data. Machine-learning assistance in research and drafting is disclosed in the manuscript. Provenance and SHA-256 inventory are provided; see `PROVENANCE.json` and `MANIFEST.json`.

## Citation and rights

Please cite the repository through [`CITATION.cff`](CITATION.cff), with the version you used. The accompanying
manuscript is not a published article. See `LICENSE` and `LICENSE_STATUS.md`; the MIT licence covers the
released contents. Contact: Ehsan Akrami, ehsan.akrami2@mail.dcu.ie. Bugs can be reported through repository issues.
