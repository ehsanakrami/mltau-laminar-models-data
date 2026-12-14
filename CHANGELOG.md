# Changelog

## 0.2.0 (2026-12-14)

Adds the open study that accompanies the manuscript *Learned stabilization of incompressible flow: what
calibration recovers, what placement adds and what it costs*:

- `replay/`: the finite-element solver with its discrete adjoint, the design text with its checksum log, the
  programs and complete records of every experiment, the trained rules R1 to R4, a program that scores a new
  rule on the test cases of the manuscript, and the scripts that regenerate every number, table and figure of
  the result sections from the records;
- `models/accepted_history_networks/`: weights, model card and inference fixtures of the six accepted-history
  networks and six pressure-targeted networks of the production solver, copied unchanged from the earlier model
  release (`pc-aistab-models`, commit `c2179d1`);
- `docs/OPEN_STUDY.md`, `docs/MODEL_CARD_RULES.md`, `requirements-replay.txt`, a continuous-integration job that
  runs the solver tests and checks that the generated files come out byte for byte.

Files of release 0.1.1 are unchanged. Version 0.2.0 has no archive DOI yet; the DOI of 0.1.1 stays valid for
that version.

## 0.1.1

Finalizes the MIT-licensed Zenodo publication, DOI citation and public asset links. Model coefficients, numerical fields, inference implementation and scientific verdicts are unchanged from0.1.0. The original0.1.0 tag remains available.

## 0.1.0

Initial curated pressure45 inference/data package, experimental shared58/shared62 collections and finite-data verifier. No new fitting, PDE solves or general reliability claim.
