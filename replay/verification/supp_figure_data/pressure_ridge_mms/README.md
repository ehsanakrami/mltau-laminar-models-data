# Pressure-ridge MMS field data (supplement figure supp_ridge_mms_fields)

Archive (read only): `authors-archive:/local-research-20261202/runs/2026-10-18_mltau_pressure_learning_v10`

Case: first mesh/aspect test case (sinusoidal MMS, nu = 0.014, 20 x 12 Q1/Q1 cells, k = 1). Q1 nodal grids of the terminal fields of SH, the same-target constant (`continuous_constant`) and the pressure ridge (`continuous_affine_ridge`), read from the zip archives of the run rows and checked against the SHA-256 pinned in each row; `ridge_mms.json` holds the archived Gauss-order-20 norms and the cell multipliers c_K of each run.

| array | archive member | member SHA-256 |
|---|---|---|
| `sh_U` | fresh_controls/raw/worker_6.zip:fresh_geometry_test_mms_n20x12_nu0p014_k1_neutral/field.e | 772a4158cf6f2d112afb89acfccaceca19ecff50e9482e2823ec27fd03f52e8a |
| `const_U` | heldout_accuracy/raw/worker_0.zip:heldout_continuous_constant_fresh_geometry_test_mms_n20x12_nu0p014_k1/field.e | b9150f5f6c8f40a26c15b346a06d0016ea824ecb22bffa6301a2873f5afa6d6d |
| `ridge_U` | heldout_accuracy/raw/worker_2.zip:heldout_continuous_affine_ridge_fresh_geometry_test_mms_n20x12_nu0p014_k1/field.e | 00b24e94baa94fc4a0d51a7a0f7a747c21b6e63152ec703f8d51f3ad035bb969 |

Run rows: `TEST_INPUTS.json` (SH, SHA-256 c1963b25321afd0d9c3dc5260dd925da02dd5b4e2ad92dc895fda7ccadd79b9f) and `heldout_accuracy/ROWS.json` (models, SHA-256 e49ae02c5a313697804af4b759508270d79cc4d4a596e1775a52a610a9b71d45).
