# External Taylor-Green field data (supplement figure supp_external_tgv_errors)

Archive (read only): `authors-archive:/local-research-20261202/runs/2026-09-13_mltau_external_cost`

Q1 nodal grids (u, v, p) of the terminal fields (t = 0.1, dt = 0.001, unrefined) of SH (archive arm `sh`) and ML-S (archive arm `ml`; the run selected by the guard, damping 0.5 on nu = 0.01, 24^2) on the four Taylor-Green cases. `tgv.json` holds the archived Gauss-order-20 norms of each run.

| array | source | source SHA-256 |
|---|---|---|
| `tgv_nu0p01_n24_sh_U` | cases/tgv_nu0.01_n24_sh_r0/solve/field.e | f994205c8d11e29e7a6d0761c758d6c1a833ee3f31a5e70a6f09f663a61e05d3 |
| `tgv_nu0p01_n24_ml_U` | cases/tgv_nu0.01_n24_ml_r0/alpha0.5/field.e | 7cec056831f2d477d5c8e6de7aeb05872f49584ea39036ce378b6de6a5035391 |
| `tgv_nu0p01_n48_sh_U` | cases/tgv_nu0.01_n48_sh_r0/solve/field.e | 4369aebf4cc7547517fee2ca86833d1f4a3ce853d3965ca256b561c4560b131a |
| `tgv_nu0p01_n48_ml_U` | cases/tgv_nu0.01_n48_ml_r0/alpha1/field.e | 551ce2a0f64292b8a1e205630189fcfc197328c68592d1c7fefdf9f0752aeb59 |
| `tgv_nu0p05_n24_sh_U` | cases/tgv_nu0.05_n24_sh_r0/solve/field.e | c3fe0c2dfa0175bf50f8aadfcf048688c782c56115abfd10503dcfdbd1fe704a |
| `tgv_nu0p05_n24_ml_U` | cases/tgv_nu0.05_n24_ml_r0/alpha1/field.e | 42c8f36d7ee34d9901af0da77d16a9592b7b9235becd6978afc8aa91b0d22902 |
| `tgv_nu0p05_n48_sh_U` | cases/tgv_nu0.05_n48_sh_r0/solve/field.e | 7df328c61a2c8f337185e6767e86b4b05b294124f2643582534ac5bf75a88bad |
| `tgv_nu0p05_n48_ml_U` | cases/tgv_nu0.05_n48_ml_r0/alpha1/field.e | f42e890b9078060318c9f578eeb428774f9f8c4f255852503ead05b6cbe108d5 |

Norms from `external_results.json`, SHA-256 ba60e7ea41add94e601b33a16566875987509cb80781adb08e4ee103774ce8aa.
