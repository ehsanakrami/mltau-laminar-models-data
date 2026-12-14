# Field atlas of the matched production-solver study (plotted arrays)

Regenerate the figures: `python3 scripts/plot_elev_supp_atlas.py` (reads only this directory).
Rebuild this directory from the archive: `python3 scripts/plot_elev_supp_atlas.py --extract`
(needs netCDF4; reads the archived Exodus fields read-only).

| file | content |
|---|---|
| mms.npz, linke.npz | 240 x 240 pixel-centre samples on [0,1]^2 (float32) per method `<arm>__{speed,pressure,e_u,e_p}`: speed, mean-aligned pressure p_h - pbar_h, velocity-error magnitude, signed mean-free pressure error; `x_edges`, `y_edges` |
| contraction.npz, obstacle.npz | 384 x 128 pixel-centre samples on [0,3]x[0,1] (float32): `reference__speed`, `reference__pressure` (n = 384 Q2/Q1 reference), per admitted method `<arm>__e_u` (= |u_h - u_ref|) and `<arm>__e_p` (= p_h - p_ref, raw pressure); `mask` (fluid pixels); edges |
| *.json | case tuple, field SHA-256, integrated L2 norms (archived; analytical ones recomputed to <= 1e-10), admission/failure records, extrema, checks |
| SOURCES.json | archive sources and their SHA-256 |

Arms: `sh` SH; `analytic_constant_0` same-target constant (corpus A); `ridge_affine_0` descriptor ridge (corpus A);
`rdeploy_0` R_D (corpus A); `rsecant_0` R_S (corpus A).

## Archive sources (read-only) and SHA-256
- matched_pilot_atlas_v4/atlas_completed.json (analytical atlas receipt): e1a09734cf438cab66804dade44f034a095cd3dcc107c14732f252bd6a003479
- matched_pilot_atlas_v4/field_request.json (analytical field records): 824c9e40153823e392b44920d6c24bccc6618c0d1ce94feb8a470109ac6071dc
- job_5325618_physical_atlas_v3/atlas_completed.json (physical atlas receipt): 68450f7294395be5f05d50e00c54f707065419b7c7325c27ffaf73fc477d096f
- job_5325618_unpacked/matched/native/evaluation_results.json (physical native records): 02c5556941e916d8bcf1ca6001b2ba14be90bdd106b1607e950795ee27995fb4
- runs_2026-09-15_mltau_adaptivity_reliability/confirmation_results.json (historical R_D/R_S records): f2e4531aa773ce0c3a3acd9884df12b922effd95809b121e218e7d9bbcb2e4a0
- runs_2026-09-15_mltau_adaptivity_reliability/reference384_results.json (n = 384 references): 2a26456db2bdf979154195ebe481d36785229572a7dc556563347d42052a88d7
- arrays_backup/fig07_08_physical_fields/fig07_08_physical_fields_arrays.npz (earlier independent replay; check only): 9152d9626f032b96ba9481ef21c79cfdddc05dc5b6f818a707e4f5698b24884c
Full paths in SOURCES.json. Every Exodus field is checked against the SHA-256 in the receipts before use.

## Checks done by --extract
- Analytical cases: integrated L2 norms (velocity, mean-free pressure, divergence, pressure gauge) recomputed by
  Gauss order 20 from the archived fields equal the atlas receipt to <= 2.2e-11 relative; per-row extrema equal
  the archived warm+cold family scales to <= 1.6e-12 (pressure-gradient case: <= 8e-9; minima of the error
  magnitudes differ at 1e-9..4e-6 relative because the cold companion is not drawn).
- Physical cases: at 256 samples per unit the reference speed/pressure, |u_h - u_ref| and p_h - p_ref of every
  admitted method are bit-identical (max |diff| = 0) to the replay arrays of the earlier audit; the arrays stored
  here are sampled at 128 per unit from the same fields. The printed norms are the archived exact (polynomial
  moment) norms; midpoint sums over the stored pixels agree to 0.2%.
