# Numerical replay

## Open study of this edition (Sections 3 to 7 of the article)

`verification/headroom/` holds the finite-element solver of the study, the design text `PROTOCOL.md` with
its checksum log `protocol.sha256`, the programs of every experiment, the symbolic and numerical checks of
the wall-row condition (`lemma/`) and, under `results/`, the records of every experiment (one JSON line per
case), the analysis summaries and the run logs. Its `README.md` describes the layout. Run from that
directory with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`:

```bash
python3 tests.py; python3 tests_d2.py; python3 tests_graded.py; python3 tests_score.py
python3 score_rule.py example_rule.py --groups i --max-n 16 --out score-example
```

From the archive root, the number and table files of the article (`data/elev_20261213/`) are regenerated
byte for byte from the records by

    python3 scripts/make_calibration_tex.py
    python3 scripts/make_e_tex.py
    python3 scripts/make_placement_tex.py
    python3 scripts/make_price_tex.py
    python3 scripts/make_protocol_tex.py
    python3 scripts/make_s26_pressure_controls.py data/elev_20261213/feedback_safeguard_physical_analysis.json rows.tex

and the figures (`figures/elev_20261213/`) by

    python3 scripts/plot_anisotropic.py
    python3 scripts/plot_elev_production.py
    python3 scripts/plot_elev_supp_atlas.py
    python3 scripts/plot_elev_supp_canonical.py
    python3 scripts/plot_elev_supp_cavity_transfer.py
    python3 scripts/plot_elev_supp_cylinder_fields.py
    python3 scripts/plot_elev_supp_dfg_contract.py
    python3 scripts/plot_elev_supp_external_tgv.py
    python3 scripts/plot_elev_supp_fd_resolution.py
    python3 scripts/plot_elev_supp_frontier.py
    python3 scripts/plot_elev_supp_mean_preserving.py
    python3 scripts/plot_elev_supp_oseen_mixture.py
    python3 scripts/plot_elev_supp_physical_generalization.py
    python3 scripts/plot_elev_supp_pressure_learning.py
    python3 scripts/plot_elev_supp_pressure_oracle.py
    python3 scripts/plot_elev_supp_pressure_ridge_mms.py
    python3 scripts/plot_elev_supp_safeguard_fields.py
    python3 scripts/plot_elev_supp_seeded_pool.py
    python3 scripts/plot_elev_supp_spatial_network.py
    python3 scripts/plot_ladder.py
    python3 scripts/plot_placement_fields.py
    python3 scripts/plot_price.py
    python3 scripts/plot_regime_map.py
    python3 scripts/plot_rules.py
    python3 scripts/plot_wall_consistency.py

`verification/cost_study/` holds the data and programs of that study (its README describes them); the generators above read it.

The figure scripts of the supplement render from the data stored under `verification/supp_figure_data/`;
their optional `--extract` step reads the authors' archive, which is not part of this package. The run that
was set aside before analysis (a first timing attempt on a loaded machine) is not included.

## Earlier replay (kept unchanged)

This companion archive contains the exact pressure witness, cycle summaries,
Gauss-20 ridge scorecard inputs, and the saved native Taylor–Green fields.
The independent Oseen and Stokes programs generate their own systems and
loads. The verification directory documents the experiment settings and
which computations the records support.

## Run the checks

Use Python 3, NumPy, SciPy, Matplotlib, netCDF4, and scikit-fem for the 3D
control. The verified numerical environment used NumPy 2.3.5, SciPy 1.16.3,
Matplotlib 3.10.7, netCDF4 1.7.5.1 and scikit-fem 12.0.2. Run these commands
from the extracted directory.

```bash
sha256sum -c SHA256SUMS
python3 verification/replay_pressure_ridge.py pressure_ridge --out ridge-readback.json
python3 verification/replay_dfg_summary.py dfg/fine_cycle_summary.json \
  dfg/official_cycle_summary.json --out dfg-readback.json
OPENBLAS_NUM_THREADS=1 python3 verification/oseen_q1_factorial.py > oseen-readback.json
OPENBLAS_NUM_THREADS=1 python3 verification/stokes_3d_mms.py > stokes-readback.json
OPENBLAS_NUM_THREADS=1 python3 verification/read_native_tgv.py native_tgv --out tgv-readback.json
```

Compare the ridge output with `verification/pressure_ridge_plot_data.json`.
Compare the cylinder ratios, including reference tags, with
`dfg/expected_ratios.json`. Its input digest keys refer to the full retained
records, while the replay reads digest-bound extracts with the same six
cycle values. The native reader returns status 1 for the preserved failed
case and writes the derived fields for the nineteen completed trajectories.
The original receipts and complete field-readback reference are in
`native_tgv/FINAL_ARCHIVE.json` and `native_tgv/DERIVED_R2.json`.

```bash
cd rank_one
sha256sum -c SHA256SUMS
python3 scripts/verify_rank_one_exact.py \
  public-v0.1.1/verification/linear_pressure/pressure_certificate_data.npz \
  --check --print-load
```

The exact result is `exact_replay.json`, with the lower bound
`1.0185603758` and 57 rational coefficients. The need for a common increase
applies to the reduced norm budgets after projection-floor subtraction.
The v0.1.1 matrices, catalogue and original linear verifier retain their
public MIT licence.

From the archive root, `python3 scripts/plot_cmame_verification.py --out
rebuilt-figures` and `python3 scripts/plot_cmame_scorecards.py --out
rebuilt-figures` regenerate six reviewed panels. Running
`python3 scripts/render_cmame_tables.py` refreshes the four norm tables.
Fresh native trajectories require the compatible private native solver
runtime described in the verification records. The full training and
historical benchmark campaigns are retained by the authors.


## Fixed-load threshold and similarity test

Run the following command at the archive root for the exact two-sided check.

```bash
python3 verification/primal.py rank_one/public-v0.1.1/verification/linear_pressure/pressure_certificate_data.npz
python3 scripts/plot_similarity.py --out rebuilt-figures
```

The first command checks the strict bounds 1.0185603758731 and
1.0185603758732 for the same normalized load. The second redraws the
new pressure comparison after the preceding plotting commands. See
verification/similarity/README.md for the two ridge fits, independent
steady solver, quadrature repeats and all 120 method positions.


## Direct comparisons and independent three-dimensional study

From the archive root, use the commands below. The stand-alone field
audit also requires SymPy. The neural weight check only needs NumPy.

    python3 verification/direct_comparisons.py
    python3 verification/brick3d/analyze.py
    OPENBLAS_NUM_THREADS=1 python3 verification/brick3d/independent.py
    python3 scripts/plot_brick3d.py --out rebuilt-figures --tables rebuilt-tables
    python3 verification/brick3d/gpu_pilot.py verification/similarity/release verification/brick3d/pilot --check

See verification/brick3d/README.md for full teacher generation, refitting,
steady simulations and decision checks. The archived 2D neural pilot
is separate from that three-dimensional calculation. Its fitting script
is optional and no cluster command is needed to reproduce the scores.
