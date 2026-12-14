# Spatial-network field data (supplement figures supp_mls_*_fields)

Archive (read only): `authors-archive:/local-research-20261202/runs/2026-09-13_mltau_pressure_curvature`

Q1 nodal grids of the terminal fields of five arms (archive arm keys: sh = SH, oc = coth, mrss = metric, dsat_norm = directional coth, ml = ML-S) on two cases, extracted from the solver output `originals/cases/<case>_<arm>/field.e` and checked against the SHA-256 recorded in `original_metrics.json`.

| file | content | source | source SHA-256 |
|---|---|---|---|
| mms.npz `sh_U` | nodal (u, v, p), shape (129, 129, 3) | originals/cases/mms_sh/field.e | 239ff5317a9c134626fe954c50ff393724f2c2ef2259334e95f1aff3510e5dbf |
| mms.npz `oc_U` | nodal (u, v, p), shape (129, 129, 3) | originals/cases/mms_oc/field.e | e88677b2bb8a33a6652c923cffe7176fd011baa3419dd929439ff4d831806dc5 |
| mms.npz `mrss_U` | nodal (u, v, p), shape (129, 129, 3) | originals/cases/mms_mrss/field.e | 5f4d0317b536bba46ee942b4c4ad65250037870a8a71b760bdc362ce7cad0786 |
| mms.npz `dsat_norm_U` | nodal (u, v, p), shape (129, 129, 3) | originals/cases/mms_dsat_norm/field.e | 236f18c120c7b46defa0a14c7da517dd5d39dd06de69bd8ce2dd9096bb3084c0 |
| mms.npz `ml_U` | nodal (u, v, p), shape (129, 129, 3) | originals/cases/mms_ml/field.e | 9c33c63b2652b42354fa2e90a8522b50e4293137bcd016bf646fb672b3965644 |
| aniso96.npz `sh_U` | nodal (u, v, p), shape (13, 97, 3) | originals/cases/aniso96_sh/field.e | 5aa1c00786b94cc6a12315ace1b2ba5de68ece13fc5626279885cf77d3ae5498 |
| aniso96.npz `oc_U` | nodal (u, v, p), shape (13, 97, 3) | originals/cases/aniso96_oc/field.e | 2aad189ffaff0ca2cb3d89f882866e5b01871e5da82b8332b201b1fbf4fbc9a8 |
| aniso96.npz `mrss_U` | nodal (u, v, p), shape (13, 97, 3) | originals/cases/aniso96_mrss/field.e | b0174a54a700b30ee5fbe66de3fda759956543e88ca6e7cfa7f55c943bcf3d95 |
| aniso96.npz `dsat_norm_U` | nodal (u, v, p), shape (13, 97, 3) | originals/cases/aniso96_dsat_norm/field.e | ba47530a530e12172c998a313771b6ba9b0765283e707611e917aad5ca81c024 |
| aniso96.npz `ml_U` | nodal (u, v, p), shape (13, 97, 3) | originals/cases/aniso96_ml/field.e | 5e51c99273302c1663caace73e592e830d35fb73f1de5e8c0f0a39854035c6cb |

`<case>.json` holds the archived Gauss-order-20 norms (`velocity_L2`, `p_L2`, `div_L2`, `p_gauge`) and the colour ranges recorded with the old figure; source `original_metrics.json` SHA-256 616660ee851dd0ddd50608bb06bba5c44d0be3b68807168dcb6366eb585623fc.
