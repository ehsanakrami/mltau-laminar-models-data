# Pressure-headroom pilot field data (supplement figure supp_pressure_oracle_mms_errors)

Archive (read only): `authors-archive:/local-research-20261202/runs/2026-10-10_mltau_research_audit/pressure_harvest_5325867_v4/study/pressure_pilot` (run directories) and `authors-archive:/local-research-20261202/runs/2026-10-10_mltau_research_audit/pressure_oracle_atlas_5325867_v5` (records and colour ranges of the former figures).

Case `train2_00_mms`: sinusoidal MMS, 24 x 24 Q1/Q1 cells, nu = 0.02, cold start. Q1 nodal grids of the terminal fields of the four displayed runs, checked against the field SHA-256 of the run rows; `oracle.json` holds the archived Gauss-order-20 norms, the cell multipliers (minimum, maximum) and the former colour ranges.

| array | run | field.e SHA-256 |
|---|---|---|
| `sh_U` | cases/pilot/train2_00_mms_sh_r0 | 4719d214f0a0c593a8c65042f08317c7d4866b1f6d218c93ed0acc3003d8fe1c |
| `global_pressure_U` | cases/pilot/train2_00_mms_global_pressure_r6_r0 | d733d193e9b9e4f560a29a147306ef1807c33a543b4a50b856462e44efc3afc8 |
| `teacher_velocity_U` | cases/pilot/train2_00_mms_local_velocity_i5_b0_r0 | 803a18c47d239e42e8104583e29fdc3617ba239b773f2fc3a5bae055e80d5d2a |
| `teacher_pressure_U` | cases/pilot/train2_00_mms_local_pressure_i24_b1_r0 | ffe757c5786d5faf550d583383e140f2d84011b05659aca038bdd474f21e85d0 |

Run rows `train2_00_mms_results.json` SHA-256 95c026c76c0b6e6c53539e404f7420701ef18c4606bed2b568323c0d456f07ab; former records `records.json` SHA-256 30f06fea8542adedeb607c7953577ec4dd7a902220630447b6867e4861fdddb4.
