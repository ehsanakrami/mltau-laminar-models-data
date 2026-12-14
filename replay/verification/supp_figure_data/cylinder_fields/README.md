# Fine-mesh cylinder fields (plotted arrays)

Regenerate: `python3 scripts/plot_elev_supp_cylinder_fields.py`; rebuild from the archive with `--extract`.

| file | content |
|---|---|
| speed.npz, pressure.npz | 825 x 154 pixel-centre samples on [0,2.2]x[0,0.41] m (float32), NaN inside the cylinder: speed |u| and kinematic pressure p for `reference` (same-form Q2 on the 33,000-cell mesh), `sh`, `mrss` (metric, unit multipliers; "physical MRSS"), `fixed` (tuned pair (2, 0.5)), `blind8_0` (B_8, corpus A), `rdeploy_0` (R_D, corpus A), `rsecant_0` (R_S, corpus A); `x`, `y` (pixel centres), `mask` |
| meta.json | shared colour limits on the 1650 x 308 grid of the former figure (recomputed and archived) |
| SOURCES.json | archive sources and SHA-256 |

## Archive sources (read-only) and SHA-256
- 2026-09-21_mltau_dfg_completion/parent_audit/fields/vector_laplacian__fine__2__sh.npz (reference): d1de35ed4753adda2fd888026d7db870e610a699374f8161e25497a20a5c619b
- .../vector_laplacian__fine__1__sh.npz: 3fc4c75df47c204bd2bfd928d2b75ad2b4239d533a2f0dc9aa39232bf3e18823
- .../vector_laplacian__fine__1__mrss.npz: f74ac42361f013c2a9c6ef73f1691e4252d66b97ac1e27ffaf2a80752d14f1a0
- .../vector_laplacian__fine__1__fixed.npz: 9aefcd564893c8be30a3046668ff60bda7bdc53099c5e67603c30d2340ee6f7c
- 2026-09-21_mltau_dfg_completion/extra_fields/vector_laplacian__fine__blind8_0.npz: 679a288816c9883a1a6a91b44bb8eb5026ba0c08223b96cd1a730fe55ed5f1db
- .../vector_laplacian__fine__1__rdeploy_0.npz: 5f3d68e9200b10064db2dbcbb1ae8f0aaf95c74baf70b3268b9dd2e703807d69
- .../vector_laplacian__fine__1__rsecant_0.npz: c3ed480ee4f3a02c36626d9581cabd77ba4a3d5eba1d1965b108ccfcfe3c7136
- 2026-09-21_mltau_dfg_completion/receipts/plot_contract.json (receipt of the former figure): 909128e3b6d6ab31e1adfd094156fe6f7f0254036d114d151878985c4f13f3c6
- 2026-09-20_mltau_dfg_contract/isoparametric.py (archived sampler, imported read-only): 32bdde483aa8efbb7a941c85ae9008d093169416de84a0ae1b8d0a819864e430
- arrays_backup/fig23_dfg_fields/fig23_dfg_fields_display.npz (earlier independent replay; check only): 4896954ae8047227fb22d3ffbe2bff0d22c4762ed57c7e32c2d315e5f3fe0e44
Each field file is checked against the SHA-256 recorded in the run receipts.

## Checks done by --extract
- Shared colour limits on the former 1650 x 308 grid (speed 8.856e-9 .. 0.40723, pressure -0.012489 .. 0.13416)
  equal the receipt of the former figure exactly (relative difference 0); sample count 503,784 equal.
- |u_h - u_ref| and |p_h - p_ref| of the six arms on that grid are bit-identical to the earlier replay arrays.
